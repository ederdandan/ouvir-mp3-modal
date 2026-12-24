# Cifra pelo motor BTC (Bi-directional Transformer for Chord
# Recognition, Park et al., ISMIR 2019 — github.com/jayg996/BTC-ISMIR19).
# Codigo MIT (btc/LICENSE-BTC); pesos treinados em corpora de pesquisa,
# uso NAO comercial — o Ouvir MP3 e ferramenta pessoal do Eder.
# Os pesos nao ficam no repo: a imagem Modal baixa e confere o sha256.
import os
import subprocess
import tempfile
import time

RAIZES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
QUALIDADES = ['min', 'maj', 'dim', 'aug', 'min6', 'maj6', 'min7',
              'minmaj7', 'maj7', '7', 'dim7', 'hdim7', 'sus2', 'sus4']
CONFIG = {
    'feature_size': 144, 'timestep': 108, 'num_chords': 170,
    'input_dropout': 0.2, 'layer_dropout': 0.2, 'attention_dropout': 0.2,
    'relu_dropout': 0.2, 'num_layers': 8, 'num_heads': 4,
    'hidden_size': 128, 'total_key_depth': 128, 'total_value_depth': 128,
    'filter_size': 128, 'probs_out': False,
}
PESOS = os.environ.get('BTC_PESOS', '/root/btc_model_large_voca.pt')

_cache = {}


def _rotulo(indice):
    if indice == 169:
        return 'N'
    if indice == 168:
        return 'X'
    raiz = RAIZES[indice // 14]
    qualidade = QUALIDADES[indice % 14]
    return raiz if qualidade == 'maj' else f'{raiz}:{qualidade}'


def _carregar(device):
    chave = str(device)
    if chave not in _cache:
        import torch

        from btc.modelo import BTC_model

        modelo = BTC_model(config=CONFIG).to(device)
        ckpt = torch.load(PESOS, map_location=device, weights_only=False)
        modelo.load_state_dict(ckpt['model'])
        modelo.eval()
        _cache[chave] = (modelo, ckpt['mean'], ckpt['std'])
    return _cache[chave]


def cifrar_audio(dados: bytes) -> dict:
    """Bytes de audio (mp3/m4a/wav...) -> dict do cifra.json.

    Levanta excecao limpa se o audio nao decodificar; quem chama decide
    o fallback (o app mantem a cifra do motor local)."""
    import librosa
    import numpy as np
    import torch

    t0 = time.time()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    modelo, mean, std = _carregar(device)
    with tempfile.TemporaryDirectory() as pasta:
        entrada = os.path.join(pasta, 'musica.bin')
        wav_path = os.path.join(pasta, 'musica.wav')
        with open(entrada, 'wb') as f:
            f.write(dados)
        # ffmpeg decodifica qualquer formato (m4a nao abre no soundfile)
        proc = subprocess.run(
            ['ffmpeg', '-y', '-v', 'error', '-i', entrada,
             '-ac', '1', '-ar', '22050', wav_path],
            capture_output=True, timeout=120)
        if proc.returncode != 0 or not os.path.exists(wav_path):
            raise ValueError('nao consegui decodificar o audio')
        wav, sr = librosa.load(wav_path, sr=22050, mono=True)
    if len(wav) < 22050:
        raise ValueError('audio curto demais para cifrar')
    duracao = len(wav) / 22050
    # CQT em blocos de 10 s, igual ao treino do BTC (108 quadros/bloco)
    blocos, pos, passo = [], 0, 22050 * 10
    while pos < len(wav):
        blocos.append(librosa.cqt(
            wav[pos:pos + passo], sr=sr, n_bins=144, bins_per_octave=24,
            hop_length=2048))
        pos += passo
    feat = np.log(np.abs(np.concatenate(blocos, axis=1)) + 1e-6)
    feat = (feat.T - mean) / std
    n_ts = CONFIG['timestep']
    pad = n_ts - (feat.shape[0] % n_ts)
    feat = np.pad(feat, ((0, pad), (0, 0)))
    unidade = 10.0 / n_ts
    segmentos, anterior, inicio = [], None, 0.0
    with torch.no_grad():
        x = torch.tensor(feat, dtype=torch.float32).unsqueeze(0).to(device)
        for t in range(feat.shape[0] // n_ts):
            saida, _ = modelo.self_attn_layers(
                x[:, n_ts * t:n_ts * (t + 1), :])
            pred, _ = modelo.output_layer(saida)
            for i, p in enumerate(pred.squeeze().tolist()):
                tempo = unidade * (n_ts * t + i)
                if anterior is None:
                    anterior, inicio = p, 0.0
                elif p != anterior:
                    segmentos.append({'inicio': round(inicio, 2),
                                      'fim': round(tempo, 2),
                                      'acorde': _rotulo(anterior)})
                    inicio, anterior = tempo, p
    segmentos.append({'inicio': round(inicio, 2),
                      'fim': round(duracao, 2),
                      'acorde': _rotulo(anterior)})
    return {'motor': 'btc', 'versao': 1,
            'tempo_s': round(time.time() - t0, 1),
            'segmentos': segmentos}
