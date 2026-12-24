# Ouvir MP3 — separador na nuvem (Modal)

Conta única (Eder), plano Starter com US$ 30/mês de crédito.
Trava obrigatória antes de publicar: em Usage & Billing, orçamento do
workspace = US$ 30 e limite de gasto (spend limit) = US$ 0.

Antes do deploy, criar o segredo (a senha dos amigos):
`modal secret create ouvir-mp3-senha SENHA_AMIGOS=<senha>`
Sem esse segredo o endpoint recusa tudo (fail-closed); a senha vai no
cabeçalho `x-senha`, nunca na URL.

Publicar: `modal deploy app.py` (precisa de `modal` e `fastapi` no
ambiente local). O app Android chama o endpoint com a senha e recebe um
ZIP com as 6 trilhas. GPU T4, no máximo 1 container, desliga 30 s depois
do uso pra não gastar crédito à toa.

## Cifra (motor BTC, v0.19)

A cifra vem do BTC (Bi-directional Transformer for Chord Recognition,
Park et al., ISMIR 2019 — github.com/jayg996/BTC-ISMIR19), rodando em
paralelo com a separação e também sozinho no `POST /cifra` (CPU, sem
reseparar). Código MIT (ver `btc/LICENSE-BTC`); os pesos foram treinados
em corpora de pesquisa e são de **uso não comercial** — o Ouvir MP3 é
ferramenta pessoal. Os pesos não ficam neste repo: a imagem baixa e
confere o sha256. Se o BTC falhar, a separação termina normal e o app
mantém a cifra do motor local.
