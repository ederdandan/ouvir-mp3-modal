# Ouvir MP3 — separador + letra na nuvem (Modal, GPU T4)
# Conta unica do Eder; o app chama com a senha dos amigos no cabecalho.
import json
import os
import subprocess
import time
import uuid

import modal
from fastapi import FastAPI, Header, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware

app = modal.App("ouvir-mp3-separador")
volume = modal.Volume.from_name("ouvir-mp3-trabalhos", create_if_missing=True)

imagem = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "curl")
    .pip_install("numpy", "torch", "torchaudio", "demucs", "librosa",
                 "openai-whisper", "yt-dlp", "fastapi[standard]", "python-multipart")
    .run_commands(
        "python -c \"from demucs.pretrained import get_model; get_model('htdemucs_6s'); get_model('htdemucs')\"",
        "python -c \"import whisper; whisper.load_model('small')\"",
        # Pesos do BTC (uso nao comercial, ver btc_cifra.py): baixados na
        # imagem, fora do repo, com sha256 conferido.
        "curl -sL https://raw.githubusercontent.com/jayg996/BTC-ISMIR19/master/test/btc_model_large_voca.pt"
        " -o /root/btc_model_large_voca.pt"
        " && echo '1673d23f8f9a55ae7f9e8b80a51da616debb22675b8d8b67ea6ce0ef37b0ab51  /root/btc_model_large_voca.pt'"
        " | sha256sum -c -",
    )
    .add_local_python_source("btc_cifra", "btc")
)

NOMES = {"vocals": "voz", "drums": "bateria", "bass": "baixo",
         "guitar": "guitarra", "piano": "piano", "other": "outros"}
ORDEM = ["voz", "bateria", "baixo", "guitarra", "piano", "outros",
         "cordas", "acompanhamento", "resto"]
# modo -> (modelo, saidas). Violao e viola nao se separam entre si:
# os dois caem juntos em "cordas" (guitar+other do modelo de 6 trilhas).
MODOS = {
    "voz-violao": ("htdemucs", ["voz", "acompanhamento"]),
    "voz-cordas": ("htdemucs_6s", ["voz", "cordas", "resto"]),
    "banda": ("htdemucs_6s",
              ["voz", "bateria", "baixo", "guitarra", "piano", "outros"]),
}
INSTRUMENTOS_VALIDOS = ORDEM[:]  # voz,bateria,baixo,guitarra,piano,outros,cordas,acompanhamento,resto
EXTRAS = ["pad", "piano-gerado", "baixo-gerado", "bateria-gerada",
          "segunda-voz", "terca-voz", "voz-grave", "voz-aguda"]


def gravar_status(job_id, fase, prontos, erro="", extras=None):
    pasta = f"/trabalhos/{job_id}"
    os.makedirs(pasta, exist_ok=True)
    status = {"fase": fase, "prontos": prontos, "erro": erro}
    if extras:
        status.update(extras)
    with open(f"{pasta}/status.json", "w") as f:
        json.dump(status, f)
    volume.commit()


@app.cls(image=imagem, gpu="T4", timeout=900, scaledown_window=180,
         max_containers=1, volumes={"/trabalhos": volume})
class Separador:
    @modal.enter()
    def carregar(self):
        self.modelos = {}
        self.whisper = None

    def modelo(self, nome):
        if nome not in self.modelos:
            from demucs.pretrained import get_model
            m = get_model(nome)
            m.cuda().eval()
            self.modelos[nome] = m
        return self.modelos[nome]

    @modal.method()
    def separar_trabalho(self, job_id: str, dados: bytes,
                         modo: str = "banda", instrumentos: str = "",
                         hifi: bool = False):
        import tempfile
        from concurrent.futures import ThreadPoolExecutor

        import torch
        from demucs.apply import apply_model
        from demucs.audio import AudioFile, save_audio

        if modo not in MODOS:
            modo = "banda"
        pedidos = [n.strip() for n in (instrumentos or "").split(",")
                   if n.strip() in INSTRUMENTOS_VALIDOS]
        # ordem canonica, sem repetir
        pedidos = [n for n in ORDEM if n in pedidos]
        if pedidos:
            # personalizado: modelo de 6 trilhas calcula tudo numa
            # passada e entregamos so o que foi pedido
            nome_modelo, saidas = "htdemucs_6s", pedidos
        else:
            nome_modelo, saidas = MODOS[modo]
        model = self.modelo(nome_modelo)
        prontos = []
        t0 = time.time()
        # Cifra BTC em paralelo com a separacao: nao atrasa as trilhas
        # nem segura o play. Se falhar, o app mantem a cifra local.
        import threading

        from btc_cifra import cifrar_audio

        resultado_cifra = {}

        def _cifrar():
            try:
                resultado_cifra["cifra"] = cifrar_audio(dados)
            except Exception as e:  # noqa: BLE001
                resultado_cifra["erro"] = str(e)[:200]

        fio_cifra = threading.Thread(target=_cifrar, daemon=True)
        fio_cifra.start()
        try:
            gravar_status(job_id, "separando", prontos)
            with tempfile.TemporaryDirectory() as pasta:
                entrada = os.path.join(pasta, "musica.mp3")
                with open(entrada, "wb") as f:
                    f.write(dados)
                wav = AudioFile(entrada).read(
                    streams=0, samplerate=model.samplerate,
                    channels=model.audio_channels)
                ref = wav.mean(0)
                wav = (wav - ref.mean()) / (ref.std() + 1e-8)
                with torch.no_grad():
                    fontes = apply_model(
                        model, wav[None].cuda(), device="cuda",
                        overlap=0.1 if (modo == "voz-violao"
                                        and not pedidos) else 0.25,
                        progress=False)[0].cpu()
                fontes = fontes * ref.std() + ref.mean()
                por_nome = {NOMES[n]: f
                            for f, n in zip(fontes, model.sources)}
                if pedidos or nome_modelo == "htdemucs_6s":
                    # todas as derivadas disponiveis; entrega so saidas
                    faixas = {
                        "voz": por_nome["voz"],
                        "bateria": por_nome["bateria"],
                        "baixo": por_nome["baixo"],
                        "guitarra": por_nome["guitarra"],
                        "piano": por_nome["piano"],
                        "outros": por_nome["outros"],
                        "cordas": por_nome["guitarra"] + por_nome["outros"],
                        "resto": (por_nome["bateria"] + por_nome["baixo"]
                                  + por_nome["piano"]),
                        "acompanhamento": sum(
                            f for n, f in por_nome.items() if n != "voz"),
                    }
                else:  # voz-violao no modelo de 4 fontes
                    faixas = {
                        "voz": por_nome["voz"],
                        "acompanhamento": sum(
                            f for n, f in por_nome.items() if n != "voz"),
                    }
                destino = f"/trabalhos/{job_id}"
                os.makedirs(destino, exist_ok=True)
                voz_wav = os.path.join(pasta, "voz.wav")
                save_audio(faixas["voz"], voz_wav,
                           samplerate=model.samplerate)

                def codificar(base):
                    wav_path = os.path.join(pasta, f"{base}.wav")
                    if base != "voz":
                        save_audio(faixas[base], wav_path,
                                   samplerate=model.samplerate)
                    # padrao 160k (rapido); HI-FI 320k (qualidade maxima)
                    subprocess.run(
                        ["ffmpeg", "-y", "-v", "error", "-i", wav_path,
                         "-codec:a", "libmp3lame",
                         "-b:a", "320k" if hifi else "160k",
                         f"{destino}/{base}.mp3"], check=True)
                    return base

                # voz primeiro sozinha (se pedida), resto em paralelo
                if "voz" in saidas:
                    prontos.append(codificar("voz"))
                    gravar_status(job_id, "separando", prontos)
                restantes = [n for n in saidas if n != "voz"]
                with ThreadPoolExecutor(max_workers=3) as ex:
                    for base in ex.map(codificar, restantes):
                        prontos.append(base)
                        gravar_status(job_id, "separando", prontos)
                print(f"[tempos] modo={modo} trilhas em "
                      f"{time.time() - t0:.1f}s")
                gravar_status(job_id, "letra", prontos)
                try:
                    letra = self.transcrever(voz_wav)
                except Exception as e:
                    letra = [{"inicio": 0, "fim": 0,
                              "texto": f"[letra falhou: {e}]"[:200]}]
                with open(f"{destino}/letra.json", "w") as f:
                    json.dump(letra, f, ensure_ascii=False)
                prontos.append("letra")
                # espera a cifra so ate aqui (trilhas e letra ja prontas);
                # estourando o teto, termina sem cifra em vez de travar
                fio_cifra.join(timeout=120)
                extras = {}
                if "cifra" in resultado_cifra:
                    with open(f"{destino}/cifra.json", "w") as f:
                        json.dump(resultado_cifra["cifra"], f,
                                  ensure_ascii=False)
                    prontos.append("cifra")
                    print(f"[tempos] cifra BTC em "
                          f"{resultado_cifra['cifra']['tempo_s']}s "
                          f"(paralela a separacao)")
                else:
                    extras["cifra_erro"] = resultado_cifra.get(
                        "erro", "cifra demorou demais")
                gravar_status(job_id, "pronto", prontos, extras=extras)
                print(f"[tempos] modo={modo} total com letra "
                      f"{time.time() - t0:.1f}s")
        except Exception as e:  # noqa: BLE001
            gravar_status(job_id, "erro", prontos, str(e)[:300])
            raise

    def transcrever(self, voz_wav):
        if self.whisper is None:
            import whisper
            self.whisper = whisper.load_model("small", device="cuda")
        resultado = self.whisper.transcribe(
            voz_wav, language="pt", fp16=True, temperature=0,
            condition_on_previous_text=False)
        letra = []
        for s in resultado["segments"]:
            texto = s["text"].strip()
            if texto and texto not in ("♪", "♫"):
                letra.append({"inicio": round(s["start"], 2),
                              "fim": round(s["end"], 2), "texto": texto})
        return letra


web = FastAPI()
web.add_middleware(
    CORSMiddleware,
    allow_origins=["https://ederdandan.github.io",
                   "http://localhost:8000", "http://127.0.0.1:8000",
                   "http://localhost:8765", "http://127.0.0.1:8765"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["x-senha", "content-type"],
)


def conferir_senha(x_senha):
    esperada = os.environ.get("SENHA_AMIGOS", "")
    if not esperada or x_senha != esperada:
        raise HTTPException(status_code=401, detail="Senha incorreta.")


@web.post("/trabalho")
async def criar_trabalho(request: Request,
                         x_senha: str = Header(default="")):
    conferir_senha(x_senha)
    form = await request.form()
    arquivo = form["arquivo"]
    modo = str(form.get("modo", "banda"))
    if modo not in MODOS:
        modo = "banda"
    instrumentos = str(form.get("instrumentos", "") or "")
    pedidos = [n.strip() for n in instrumentos.split(",")
               if n.strip() in INSTRUMENTOS_VALIDOS]
    pedidos = [n for n in ORDEM if n in pedidos]
    hifi = str(form.get("hifi", "0")).strip().lower() in ("1", "true", "sim")
    dados = await arquivo.read()
    if len(dados) > 90 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Arquivo maior que 90 MB.")
    job_id = uuid.uuid4().hex[:16]
    gravar_status(job_id, "na fila", [])
    Separador().separar_trabalho.spawn(
        job_id, dados, modo, ",".join(pedidos), hifi)
    return {"id": job_id, "modo": modo,
            "instrumentos": pedidos, "hifi": hifi}


@web.get("/trabalho/{job_id}")
async def ver_trabalho(job_id: str, x_senha: str = Header(default="")):
    conferir_senha(x_senha)
    volume.reload()
    caminho = f"/trabalhos/{job_id}/status.json"
    if not os.path.exists(caminho):
        raise HTTPException(status_code=404, detail="Trabalho nao encontrado.")
    with open(caminho) as f:
        return json.load(f)


@web.get("/arquivo/{job_id}/{nome}")
async def baixar(job_id: str, nome: str,
                 x_senha: str = Header(default="")):
    conferir_senha(x_senha)
    if nome not in [f"{n}.mp3" for n in ORDEM] + ["letra.json", "musica.mp3", "conferencia.json", "cifra.json"] + [f"{n}.mp3" for n in EXTRAS]:
        raise HTTPException(status_code=404, detail="Arquivo invalido.")
    volume.reload()
    caminho = f"/trabalhos/{job_id}/{nome}"
    if not os.path.exists(caminho):
        raise HTTPException(status_code=404, detail="Ainda nao ficou pronto.")
    with open(caminho, "rb") as f:
        dados = f.read()
    tipo = "application/json" if nome.endswith(".json") else "audio/mpeg"
    return Response(content=dados, media_type=tipo)


@app.function(image=imagem, timeout=120, volumes={"/trabalhos": volume},
              secrets=[modal.Secret.from_name("ouvir-mp3-senha")])
@modal.asgi_app()
def api():
    return web


# ---------- acompanhamento gerado + vozes de harmonia ----------

NOTAS = {"C": 0, "C#": 1, "D": 2, "D#": 3, "E": 4, "F": 5, "F#": 6,
         "G": 7, "G#": 8, "A": 9, "A#": 10, "B": 11}


def _freq(midi):
    return 440.0 * 2 ** ((midi - 69) / 12)


def _tons_acorde(raiz, sufixo):
    base = 60 + raiz
    if sufixo.startswith("m") and not sufixo.startswith("maj"):
        intervalos = [0, 3, 7]
    elif sufixo == "dim":
        intervalos = [0, 3, 6]
    elif sufixo == "sus4":
        intervalos = [0, 5, 7]
    else:
        intervalos = [0, 4, 7]
    if sufixo in ("7", "m7"):
        intervalos.append(10)
    if sufixo == "maj7":
        intervalos.append(11)
    return [base + i for i in intervalos]


@app.function(image=imagem, timeout=300, volumes={"/trabalhos": volume})
def gerar_acompanhamento(job_id: str, dados: dict):
    import numpy as np

    prontos = []
    try:
        gravar_status(job_id, "gerando", prontos)
        taxa = 44100
        duracao = float(dados["duracao"])
        n = int(duracao * taxa)
        pad = np.zeros(n, dtype=np.float32)
        piano = np.zeros(n, dtype=np.float32)
        baixo = np.zeros(n, dtype=np.float32)
        bateria = np.zeros(n, dtype=np.float32)
        acordes = dados["acordes"]
        batidas = dados.get("batidas", [])
        rng = np.random.default_rng(7)
        for ac in acordes:
            ini = int(float(ac["inicio"]) * taxa)
            fim = min(n, int(float(ac["fim"]) * taxa))
            if fim <= ini:
                continue
            tons = _tons_acorde(int(ac["raiz"]), ac.get("sufixo", ""))
            t = np.arange(fim - ini) / taxa
            envelope = np.minimum(1, np.minimum(t / 0.4,
                                                (t[-1] - t) / 0.4 + 0.01))
            for midi in tons:
                f = _freq(midi)
                # pad: harmonicos suaves com leve desafinacao
                onda = (np.sin(2 * np.pi * f * t)
                        + 0.5 * np.sin(2 * np.pi * f * 2 * t)
                        + 0.25 * np.sin(2 * np.pi * f * 3.003 * t))
                pad[ini:fim] += (onda * envelope * 0.10).astype(np.float32)
                # piano: ataque nas batidas dentro do acorde
                for b in batidas:
                    if ac["inicio"] <= b < ac["fim"]:
                        bi = int(b * taxa)
                        comp = min(int(1.2 * taxa), n - bi)
                        tt = np.arange(comp) / taxa
                        nota = (np.sin(2 * np.pi * f * tt)
                                + 0.6 * np.sin(2 * np.pi * f * 2 * tt)
                                + 0.3 * np.sin(2 * np.pi * f * 3 * tt))
                        piano[bi:bi + comp] += (
                            nota * np.exp(-tt * 3.5) * 0.12).astype(np.float32)
            # baixo: fundamental uma oitava abaixo, pulso por batida
            f_baixo = _freq(tons[0] - 24)
            for b in batidas:
                if ac["inicio"] <= b < ac["fim"]:
                    bi = int(b * taxa)
                    comp = min(int(0.45 * taxa), n - bi)
                    tt = np.arange(comp) / taxa
                    baixo[bi:bi + comp] += (
                        (np.sin(2 * np.pi * f_baixo * tt)
                         + 0.3 * np.sin(4 * np.pi * f_baixo * tt))
                        * np.exp(-tt * 4) * 0.35).astype(np.float32)
        # bateria: bumbo no 1 e 3, caixa no 2 e 4, chimbal em toda batida
        for i, b in enumerate(batidas):
            bi = int(b * taxa)
            comp = min(int(0.25 * taxa), n - bi)
            tt = np.arange(comp) / taxa
            if i % 2 == 0:
                bateria[bi:bi + comp] += (
                    np.sin(2 * np.pi * (120 - 60 * tt) * tt)
                    * np.exp(-tt * 14) * 0.7).astype(np.float32)
            else:
                bateria[bi:bi + comp] += (
                    rng.standard_normal(comp)
                    * np.exp(-tt * 22) * 0.28).astype(np.float32)
            comp_h = min(int(0.06 * taxa), n - bi)
            tt_h = np.arange(comp_h) / taxa
            bateria[bi:bi + comp_h] += (
                rng.standard_normal(comp_h)
                * np.exp(-tt_h * 90) * 0.10).astype(np.float32)
        destino = f"/trabalhos/{job_id}"
        os.makedirs(destino, exist_ok=True)
        for nome, faixa in [("pad", pad), ("piano-gerado", piano),
                            ("baixo-gerado", baixo),
                            ("bateria-gerada", bateria)]:
            faixa = np.clip(faixa, -0.95, 0.95)
            estereo = np.stack([faixa, faixa], axis=1)
            bruto = (estereo * 32767).astype("<i2").tobytes()
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-f", "s16le",
                 "-ar", str(taxa), "-ac", "2", "-i", "-",
                 "-codec:a", "libmp3lame", "-b:a", "192k",
                 f"{destino}/{nome}.mp3"],
                input=bruto, check=True)
            prontos.append(nome)
            gravar_status(job_id, "gerando", prontos)
        gravar_status(job_id, "pronto", prontos)
    except Exception as e:  # noqa: BLE001
        gravar_status(job_id, "erro", prontos, str(e)[:300])
        raise


@app.function(image=imagem, timeout=300, volumes={"/trabalhos": volume})
def gerar_vozes(job_id: str, voz_mp3: bytes):
    prontos = []
    try:
        gravar_status(job_id, "gerando", prontos)
        destino = f"/trabalhos/{job_id}"
        os.makedirs(destino, exist_ok=True)
        entrada = f"{destino}/voz-entrada.mp3"
        with open(entrada, "wb") as f:
            f.write(voz_mp3)
        # harmonias e troca de registro com formante (rubberband)
        variantes = [
            ("segunda-voz", 4),    # terca maior acima
            ("terca-voz", 7),      # quinta acima
            ("voz-grave", -5),     # mais masculina/grave
            ("voz-aguda", 5),      # mais feminina/aguda
        ]
        for nome, semitons in variantes:
            fator = 2 ** (semitons / 12)
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-i", entrada,
                 "-af", f"rubberband=pitch={fator:.4f}:formant=preserved",
                 "-codec:a", "libmp3lame", "-b:a", "192k",
                 f"{destino}/{nome}.mp3"], check=True)
            prontos.append(nome)
            gravar_status(job_id, "gerando", prontos)
        gravar_status(job_id, "pronto", prontos)
    except Exception as e:  # noqa: BLE001
        gravar_status(job_id, "erro", prontos, str(e)[:300])
        raise





@web.post("/acompanhamento")
async def criar_acompanhamento(request: Request,
                               x_senha: str = Header(default="")):
    conferir_senha(x_senha)
    dados = await request.json()
    job_id = uuid.uuid4().hex[:16]
    gravar_status(job_id, "na fila", [])
    gerar_acompanhamento.spawn(job_id, dados)
    return {"id": job_id}


@web.post("/vozes")
async def criar_vozes(arquivo: UploadFile,
                      x_senha: str = Header(default="")):
    conferir_senha(x_senha)
    dados = await arquivo.read()
    job_id = uuid.uuid4().hex[:16]
    gravar_status(job_id, "na fila", [])
    gerar_vozes.spawn(job_id, dados)
    return {"id": job_id}


@app.function(image=imagem, timeout=900, volumes={"/trabalhos": volume})
def baixar_youtube(job_id: str, url: str):
    prontos = []
    try:
        gravar_status(job_id, "baixando do YouTube", prontos)
        destino = f"/trabalhos/{job_id}"
        os.makedirs(destino, exist_ok=True)
        subprocess.run(
            ["yt-dlp", "--extractor-args",
             "youtube:player_client=android_vr,tv,web_safari",
             "-x", "--audio-format", "mp3",
             "--audio-quality", "192K", "--no-playlist",
             "-o", f"{destino}/musica.%(ext)s", url],
            check=True, timeout=300)
        caminho = f"{destino}/musica.mp3"
        with open(caminho, "rb") as f:
            dados = f.read()
        prontos.append("musica")
        gravar_status(job_id, "separando", prontos)
        Separador().separar_trabalho.remote(job_id, dados)
    except Exception as e:  # noqa: BLE001
        gravar_status(job_id, "erro", prontos, str(e)[:300])
        raise


@web.post("/youtube")
async def criar_youtube(request: Request,
                        x_senha: str = Header(default="")):
    conferir_senha(x_senha)
    dados = await request.json()
    url = str(dados.get("url", ""))
    if not url.startswith("http"):
        raise HTTPException(status_code=400, detail="Link invalido.")
    job_id = uuid.uuid4().hex[:16]
    gravar_status(job_id, "na fila", [])
    baixar_youtube.spawn(job_id, url)
    return {"id": job_id}


# ---------- dupla conferencia da cifra ----------

@app.function(image=imagem, timeout=300, volumes={"/trabalhos": volume})
def conferir_cifra(job_id: str, harmonia_mp3: bytes, acordes: list):
    """Segunda opiniao: croma dos instrumentos harmonicos separados,
    comparado acorde a acorde com a analise do aparelho."""
    import subprocess as sp
    import tempfile

    import numpy as np

    prontos = []
    try:
        gravar_status(job_id, "conferindo", prontos)
        with tempfile.TemporaryDirectory() as pasta:
            entrada = f"{pasta}/harmonia.mp3"
            with open(entrada, "wb") as f:
                f.write(harmonia_mp3)
            bruto = sp.run(
                ["ffmpeg", "-v", "error", "-i", entrada,
                 "-ac", "1", "-ar", "22050", "-f", "f32le", "-"],
                capture_output=True, check=True).stdout
        audio = np.frombuffer(bruto, dtype=np.float32)
        taxa = 22050
        # croma por FFT em janelas de 4096 com salto de 2048
        janela = 4096
        salto = 2048
        hann = np.hanning(janela).astype(np.float32)
        freqs = np.fft.rfftfreq(janela, 1 / taxa)
        classes = np.full(len(freqs), -1)
        validas = (freqs >= 60) & (freqs <= 2000)
        midi = np.round(69 + 12 * np.log2(
            np.where(validas, freqs, 440) / 440)).astype(int)
        classes[validas] = midi[validas] % 12
        quadros = []
        for ini in range(0, max(1, len(audio) - janela), salto):
            trecho = audio[ini:ini + janela]
            if len(trecho) < janela:
                break
            espectro = np.abs(np.fft.rfft(trecho * hann))
            croma = np.zeros(12, dtype=np.float64)
            peso = np.sqrt(espectro) / (1 + freqs / 450)
            for c in range(12):
                croma[c] = peso[classes == c].sum()
            quadros.append(croma)
        quadros = np.array(quadros) if quadros else np.zeros((1, 12))
        tipos = [("", [0, 4, 7]), ("m", [0, 3, 7]), ("7", [0, 4, 7, 10]),
                 ("maj7", [0, 4, 7, 11]), ("m7", [0, 3, 7, 10]),
                 ("sus4", [0, 5, 7]), ("dim", [0, 3, 6])]
        resultado = []
        for ac in acordes:
            q_ini = max(0, int(float(ac["inicio"]) * taxa / salto))
            q_fim = max(q_ini + 1, int(float(ac["fim"]) * taxa / salto))
            croma = quadros[q_ini:min(q_fim, len(quadros))].mean(axis=0)
            if croma.sum() > 0:
                croma = croma / croma.sum()
            melhor = None
            for raiz in range(12):
                for sufixo, intervalos in tipos:
                    modelo = np.zeros(12)
                    for i in intervalos:
                        modelo[(raiz + i) % 12] = 1
                    modelo /= modelo.sum()
                    nota = float(np.dot(croma, modelo))
                    if melhor is None or nota > melhor[0]:
                        melhor = (nota, raiz, sufixo)
            nota, raiz2, sufixo2 = melhor
            concorda = raiz2 == int(ac["raiz"]) and sufixo2 == ac["sufixo"]
            resultado.append({
                "inicio": ac["inicio"], "raiz2": raiz2,
                "sufixo2": sufixo2, "concorda": concorda,
                "forca": round(nota, 3),
            })
        destino = f"/trabalhos/{job_id}"
        os.makedirs(destino, exist_ok=True)
        with open(f"{destino}/conferencia.json", "w") as f:
            json.dump(resultado, f)
        prontos.append("conferencia")
        gravar_status(job_id, "pronto", prontos)
    except Exception as e:  # noqa: BLE001
        gravar_status(job_id, "erro", prontos, str(e)[:300])
        raise


@web.post("/conferir")
async def criar_conferencia(request: Request,
                            x_senha: str = Header(default="")):
    conferir_senha(x_senha)
    form = await request.form()
    arquivo = form["arquivo"]
    dados = await arquivo.read()
    acordes = json.loads(form["acordes"])
    job_id = uuid.uuid4().hex[:16]
    gravar_status(job_id, "na fila", [])
    conferir_cifra.spawn(job_id, dados, acordes)
    return {"id": job_id}


# ---------- cifra nova (BTC), sem reseparar ----------

@app.function(image=imagem, timeout=300, volumes={"/trabalhos": volume})
def cifrar_trabalho(job_id: str, dados: bytes):
    """So a cifra, em CPU (sem GPU): projeto antigo ganha a cifra nova
    sem reseparar as trilhas."""
    from btc_cifra import cifrar_audio

    prontos = []
    try:
        gravar_status(job_id, "cifrando", prontos)
        cifra = cifrar_audio(dados)
        destino = f"/trabalhos/{job_id}"
        os.makedirs(destino, exist_ok=True)
        with open(f"{destino}/cifra.json", "w") as f:
            json.dump(cifra, f, ensure_ascii=False)
        prontos.append("cifra")
        print(f"[tempos] cifra BTC (so cifra) em {cifra['tempo_s']}s")
        gravar_status(job_id, "pronto", prontos)
    except Exception as e:  # noqa: BLE001
        gravar_status(job_id, "erro", prontos, str(e)[:300])
        raise


@web.post("/cifra")
async def criar_cifra(request: Request,
                      x_senha: str = Header(default="")):
    conferir_senha(x_senha)
    form = await request.form()
    arquivo = form["arquivo"]
    dados = await arquivo.read()
    if len(dados) > 90 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Arquivo maior que 90 MB.")
    job_id = uuid.uuid4().hex[:16]
    gravar_status(job_id, "na fila", [])
    cifrar_trabalho.spawn(job_id, dados)
    return {"id": job_id}
