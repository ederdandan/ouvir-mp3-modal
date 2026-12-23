# Ouvir MP3 — separador + letra na nuvem (Modal, GPU T4)
# Conta unica do Eder; o app chama com a senha dos amigos no cabecalho.
import json
import os
import subprocess
import time
import uuid

import modal
from fastapi import FastAPI, Header, HTTPException, Request, Response, UploadFile

app = modal.App("ouvir-mp3-separador")
volume = modal.Volume.from_name("ouvir-mp3-trabalhos", create_if_missing=True)

imagem = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg")
    .pip_install("numpy", "torch", "torchaudio", "demucs",
                 "faster-whisper==1.2.1", "huggingface-hub<1.0", "fastapi[standard]", "python-multipart")
    .run_commands(
        "python -c \"from demucs.pretrained import get_model; get_model('htdemucs_6s')\"",
        "python -c \"from faster_whisper import WhisperModel; "
        "WhisperModel('small', device='cpu', compute_type='int8')\"",
    )
)

NOMES = {"vocals": "voz", "drums": "bateria", "bass": "baixo",
         "guitar": "guitarra", "piano": "piano", "other": "outros"}
ORDEM = ["voz", "bateria", "baixo", "guitarra", "piano", "outros"]


def gravar_status(job_id, fase, prontos, erro=""):
    pasta = f"/trabalhos/{job_id}"
    os.makedirs(pasta, exist_ok=True)
    with open(f"{pasta}/status.json", "w") as f:
        json.dump({"fase": fase, "prontos": prontos, "erro": erro}, f)
    volume.commit()


@app.cls(image=imagem, gpu="T4", timeout=900, scaledown_window=60,
         max_containers=1, volumes={"/trabalhos": volume})
class Separador:
    @modal.enter()
    def carregar(self):
        from demucs.pretrained import get_model
        self.model = get_model("htdemucs_6s")
        self.model.cuda().eval()
        self.whisper = None

    @modal.method()
    def separar_trabalho(self, job_id: str, dados: bytes):
        import tempfile

        import torch
        from demucs.apply import apply_model
        from demucs.audio import AudioFile, save_audio

        prontos = []
        try:
            gravar_status(job_id, "separando", prontos)
            with tempfile.TemporaryDirectory() as pasta:
                entrada = os.path.join(pasta, "musica.mp3")
                with open(entrada, "wb") as f:
                    f.write(dados)
                wav = AudioFile(entrada).read(
                    streams=0, samplerate=self.model.samplerate,
                    channels=self.model.audio_channels)
                ref = wav.mean(0)
                wav = (wav - ref.mean()) / (ref.std() + 1e-8)
                with torch.no_grad():
                    fontes = apply_model(
                        self.model, wav[None].cuda(),
                        device="cuda", progress=False)[0].cpu()
                fontes = fontes * ref.std() + ref.mean()
                destino = f"/trabalhos/{job_id}"
                os.makedirs(destino, exist_ok=True)
                voz_wav = None
                # voz primeiro: a pessoa ja ouve enquanto o resto chega
                pares = sorted(zip(fontes, self.model.sources),
                               key=lambda p: ORDEM.index(NOMES[p[1]]))
                for fonte, nome in pares:
                    base = NOMES[nome]
                    wav_path = os.path.join(pasta, f"{base}.wav")
                    save_audio(fonte, wav_path,
                               samplerate=self.model.samplerate)
                    if base == "voz":
                        voz_wav = wav_path
                    subprocess.run(
                        ["ffmpeg", "-y", "-v", "error", "-i", wav_path,
                         "-codec:a", "libmp3lame", "-b:a", "256k",
                         f"{destino}/{base}.mp3"], check=True)
                    prontos.append(base)
                    gravar_status(job_id, "separando", prontos)
                gravar_status(job_id, "letra", prontos)
                try:
                    letra = self.transcrever(voz_wav)
                except Exception as e:
                    letra = [{"inicio": 0, "fim": 0,
                              "texto": f"[letra falhou: {e}]"[:200]}]
                with open(f"{destino}/letra.json", "w") as f:
                    json.dump(letra, f, ensure_ascii=False)
                prontos.append("letra")
                gravar_status(job_id, "pronto", prontos)
        except Exception as e:  # noqa: BLE001
            gravar_status(job_id, "erro", prontos, str(e)[:300])
            raise

    def transcrever(self, voz_wav):
        if self.whisper is None:
            from faster_whisper import WhisperModel
            self.whisper = WhisperModel(
                "small", device="cuda", compute_type="float16")
        segmentos, _ = self.whisper.transcribe(
            voz_wav, language="pt", vad_filter=True,
            word_timestamps=False)
        letra = []
        for s in segmentos:
            texto = s.text.strip()
            if texto and texto not in ("♪", "♫"):
                letra.append({"inicio": round(s.start, 2),
                              "fim": round(s.end, 2), "texto": texto})
        return letra


web = FastAPI()


def conferir_senha(x_senha):
    esperada = os.environ.get("SENHA_AMIGOS", "")
    if not esperada or x_senha != esperada:
        raise HTTPException(status_code=401, detail="Senha incorreta.")


@web.post("/trabalho")
async def criar_trabalho(arquivo: UploadFile,
                         x_senha: str = Header(default="")):
    conferir_senha(x_senha)
    dados = await arquivo.read()
    if len(dados) > 30 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Arquivo maior que 30 MB.")
    job_id = uuid.uuid4().hex[:16]
    gravar_status(job_id, "na fila", [])
    Separador().separar_trabalho.spawn(job_id, dados)
    return {"id": job_id}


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
    if nome not in [f"{n}.mp3" for n in ORDEM] + ["letra.json"]:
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
