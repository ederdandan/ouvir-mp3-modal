# Ouvir MP3 — separador de instrumentos na nuvem (Modal, GPU T4)
# Conta unica do Eder; o app chama com a senha dos amigos no cabecalho.
import io
import os
import time
import zipfile

import modal
from fastapi import Header, HTTPException, Response, UploadFile

app = modal.App("ouvir-mp3-separador")

imagem = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg")
    .pip_install("numpy", "torch", "torchaudio", "demucs",
                 "fastapi[standard]", "python-multipart")
    .run_commands(
        "python -c \"from demucs.pretrained import get_model; get_model('htdemucs_6s')\""
    )
)

NOMES = {"vocals": "voz", "drums": "bateria", "bass": "baixo",
         "guitar": "guitarra", "piano": "piano", "other": "outros"}


@app.cls(image=imagem, gpu="T4", timeout=600, scaledown_window=30,
         max_containers=1)
class Separador:
    @modal.enter()
    def carregar(self):
        from demucs.pretrained import get_model
        self.model = get_model("htdemucs_6s")
        self.model.cuda().eval()

    @modal.method()
    def separar(self, dados: bytes) -> tuple[bytes, float]:
        import tempfile

        import torch
        from demucs.apply import apply_model
        from demucs.audio import AudioFile, save_audio

        t0 = time.time()
        with tempfile.TemporaryDirectory() as pasta:
            entrada = os.path.join(pasta, "musica.mp3")
            with open(entrada, "wb") as f:
                f.write(dados)
            wav = AudioFile(entrada).read(
                streams=0,
                samplerate=self.model.samplerate,
                channels=self.model.audio_channels,
            )
            ref = wav.mean(0)
            wav = (wav - ref.mean()) / (ref.std() + 1e-8)
            with torch.no_grad():
                fontes = apply_model(
                    self.model, wav[None].cuda(), device="cuda", progress=False
                )[0].cpu()
            fontes = fontes * ref.std() + ref.mean()
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
                import subprocess
                for fonte, nome in zip(fontes, self.model.sources):
                    base = NOMES.get(nome, nome)
                    wav_path = os.path.join(pasta, f"{base}.wav")
                    mp3_path = os.path.join(pasta, f"{base}.mp3")
                    save_audio(fonte, wav_path, samplerate=self.model.samplerate)
                    subprocess.run(
                        ["ffmpeg", "-y", "-v", "error", "-i", wav_path,
                         "-codec:a", "libmp3lame", "-b:a", "320k", mp3_path],
                        check=True)
                    z.write(mp3_path, f"{base}.mp3")
            return buffer.getvalue(), time.time() - t0


@app.function(image=imagem, timeout=660,
              secrets=[modal.Secret.from_name("ouvir-mp3-senha")])
@modal.fastapi_endpoint(method="POST")
async def separar_endpoint(arquivo: UploadFile,
                           x_senha: str = Header(default="")):
    esperada = os.environ.get("SENHA_AMIGOS", "")
    if not esperada or x_senha != esperada:
        raise HTTPException(status_code=401, detail="Senha incorreta.")
    dados = await arquivo.read()
    if len(dados) > 30 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Arquivo maior que 30 MB.")
    zip_bytes, segundos = await Separador().separar.remote.aio(dados)
    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers={"X-Tempo-Segundos": f"{segundos:.1f}"},
    )
