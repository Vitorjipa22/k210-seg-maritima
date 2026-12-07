# Segmentação marítima na K210 (MobileNetV1 + MaSTr1325)

![Inferência: imagem, máscara real, Keras float32, kmodel uint8 simulado e K210 (hardware)](results/03_exemplos.png)

*Imagens de validação do MaSTr1325: a última coluna é a saída real da K210. Laranja = obstáculo, azul = água, verde = céu.*

Segmentação semântica em 3 classes (**obstáculo, água, céu**) rodando **inteiramente numa placa Kendryte K210**
(câmera → redução → KPU → argmax), com a MobileNetV1 (α=0,5, entrada 224×160) treinada no MaSTr1325, o dataset usado pela WaSR.

| | |
|---|---|
| mIoU de validação (float / kmodel uint8 simulado) | 0,9581 / 0,9573 |
| IoU do obstáculo (a classe difícil) | 0,89 |
| Velocidade na placa | ≈1,9 FPS (≈520 ms por quadro) |
| Tamanho do modelo | 452 648 bytes (kmodel), 1,29 MB de memória de trabalho |

O relatório técnico completo (arquitetura, treino, quantização, métricas, problemas) está em **[REPORT.md](REPORT.md)**.
As figuras estão em `results/` e a foto da montagem em `docs/montagem_hardware.png`.

## O que você precisa

**Hardware** (o usado no projeto): placa K210 Sipeed M1 com câmera, base 01Studio pyBase, OLED SSD1306 0,96" I2C (SCL=IO27, SDA=IO28)
no conector "OLED" da pyBase, cabo USB. Firmware MaixPy v0.6.3 já gravado na placa.

| | Windows 10/11 (64 bits) | Linux | macOS |
|---|---|---|---|
| Python 3.12 (64 bits) | python.org | `python3.12` do gerenciador de pacotes | python.org ou Homebrew |
| Driver USB-serial | CP210x da Silicon Labs, se a porta COM não aparecer | já vem no kernel; usuário no grupo `dialout` | CP210x da Silicon Labs, se `/dev/cu.*` não aparecer |
| Docker (só para converter modelo) | não precisa (`ncc.exe` direto) | necessário (roda o `ncc` isolado) | ver nota abaixo |
| Testado? | **não** | **sim** (Fedora, com a placa real) | **não** |

**Usar a placa e a página** (`flash_model`, `install`, `viewer`) deve funcionar nos três sistemas. **Converter um modelo novo** (`ncc`) funciona no Windows e no Linux x86_64.
O `tools/get_tools.py` não baixa o `ncc` no macOS (não há build); no Mac use o `model/trained.kfpkg` que já está no repositório, ou converta em outra máquina. Em CPU ARM com Docker, os scripts de conversão pedem `--platform linux/amd64` (emulação, não testado).
**No macOS o `requirements.txt` não instala**: ele fixa `tensorflow-cpu`, que não tem pacote para Mac (conferido com `uv pip compile`); o `requirements-board.txt` (placa e página) resolve normalmente. Para treinar num Mac seria preciso trocar por `tensorflow` (não testado). Treinar é o passo mais pesado; está pensado para CPU e leva ~11 min em um computador de 6 núcleos.

## Instalação

```powershell
# Windows (PowerShell)
git clone <url-do-repositório> k210-seg
cd k210-seg
py -3.12 -m venv .venv
.venv\Scripts\activate            # se der erro de política de execução: Set-ExecutionPolicy -Scope Process Bypass
pip install -r requirements-board.txt     # só usar a placa e a página (leve)
# ou, para também treinar/converter:  pip install -r requirements.txt   (inclui o TensorFlow, ~600 MB)
```
```bash
# Linux / macOS
git clone <url-do-repositório> k210-seg
cd k210-seg
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-board.txt     # ou requirements.txt para treinar/converter
```
Nos exemplos abaixo os comandos são iguais nos três sistemas; só mudam a ativação do ambiente, o nome da porta e a forma de definir variáveis de ambiente.
Quem só quer **ver os resultados** não precisa instalar nada: abra o [REPORT.md](REPORT.md) e as figuras em `results/`.

**Porta serial.** Os scripts acham a placa sozinhos (adaptadores CP210x, CH340, FTDI). Se houver mais de uma porta candidata, ou nenhuma for achada:
```powershell
$env:K210_PORT = "COM5"           # PowerShell      (cmd: set K210_PORT=COM5   |   Linux: export K210_PORT=/dev/ttyUSB0)
```
**Feche qualquer outro programa que use a porta** (Thonny, PuTTY, MaixPy IDE, outro terminal): só um programa por vez pode abrir a porta COM.

## Usar a placa (sem treinar nada)

O modelo treinado já está no repositório (`model/trained.kfpkg`).

```powershell
python board/flash_model.py       # grava o kmodel na flash da K210 (0x300000) via kflash; pede confirmação
python board/install.py           # grava board/main.py e board/oled.py na placa (roda sozinho ao ligar) e confere por leitura
```
Depois disso, ao ligar a placa, o `main.py` sobe sozinho: câmera + segmentação, resultado no OLED (mapa 14×10, FPS e porcentagens) e na serial.

**Página no computador** (câmera ao vivo ou imagem sua, tudo processado na K210):
```powershell
python viewer.py                  # abra http://127.0.0.1:8765/   (Ctrl-C para encerrar)
```
- Botão **Câmera (stream)**: três painéis (original, segmentação, overlay) e o FPS de inferência medido na placa.
- Botão **Enviar imagem…**: o PC envia a imagem (recortada para 4:3, 320×240, JPEG) pela serial; a K210 decodifica, reduz, roda na KPU e devolve a grade 10×14. O PC só desenha. O envio leva ~10 a 15 s a 115200 baud.
- O servidor só aceita conexões do próprio computador (127.0.0.1).
- O `viewer.py` reinicia a placa e assume o laço sem alterar o `main.py` da flash. Para a placa voltar a rodar sozinha, pressione o botão RST (ou desligue e ligue).
- A imagem original no modo câmera é uma miniatura 80×60: a 115200 baud não cabe mais que isso (a placa não tem memória para comprimir JPEG junto com o modelo).

## Reproduzir o treino e a conversão

```powershell
pip install -r requirements.txt
python data/get_mastr.py          # baixa o MaSTr1325 do site do ViCoS (confere SHA256); o dataset não está neste repositório
python train_prepare.py           # reduz para 224x160 e gera data/mastr_224x160.npz
python train.py 40                # 40 épocas (~11 min em CPU); salva model/best.weights.h5 e imprime loss/mIoU por época
python export_trained.py          # model/trained.tflite (float32) + data/calib_mastr (200 imagens de calibração)
python tools/get_tools.py         # baixa o ncc v0.2.0-beta4 (confere SHA256)
python convert/to_kmodel.py       # quantização uint8 + kmodel + kfpkg  (Windows: ncc.exe; Linux: Docker)
```
Para repetir o treino **sem** os pesos do ImageNet (experimento de controle da seção 6.2 do relatório; salva em `model/scratch.weights.h5`, sem tocar no modelo final):
```powershell
$env:INIT_WEIGHTS = "none" ; python train.py 40 ; Remove-Item Env:INIT_WEIGHTS     # Linux: INIT_WEIGHTS=none python train.py 40
```
Figuras e métricas: `python eval_float.py`, `python eval_kmodel.py` (precisa dos arquivos de `ncc infer`), `python make_figures.py`, `python plot_training.py`, `python plot_controle.py` (compara os dois logs de treino), `python eval_controle.py` (conversão e exemplos do controle; ~5 min, usa Docker no Linux).

**Variáveis úteis:** `MODEL_W` / `MODEL_H` (resolução, padrão 224×160), `TRAIN_THREADS` (threads do treino, padrão 6; diminua se o computador ficar lento).

## Arquivos grandes (Drive)

Os modelos finais (kmodel, kfpkg, tflite, pesos) **estão no git** (~4 MB). Só o cache do dataset já reduzido não cabe, e **não é necessário**: `data/get_mastr.py` + `train_prepare.py` o regeneram. Para pular o download e o pré-processamento, baixe do Drive e coloque em `data/`:

| Arquivo | Tamanho | SHA256 |
|---|---|---|
| `mastr_224x160.npz` (usado pelo treino e pelas avaliações) | 66,6 MB | `47bed0219eb7d5310f99d33223b06fa2028c0b5eb8250b05521c1256caf80a52` |
| `mastr_256x192.npz` (experimento antigo, só com `MODEL_W=256 MODEL_H=192`) | 85,4 MB | `e579e1a5d2ab0d355a98a816a34b24f6b2ed355d4e79c7eca95c4cdd68cbd7ec` |

Link: **<LINK_DO_DRIVE>** (a preencher). Confira o hash: `sha256sum data/mastr_224x160.npz` (Linux/macOS: `shasum -a 256`; Windows: `Get-FileHash data\mastr_224x160.npz`).
Esses arquivos derivam do MaSTr1325; use-os apenas conforme os termos do dataset.

## Cuidados importantes

- **Nunca use `kflash -A arquivo.kmodel`.** No kflash instalado, `-A` é o endereço de **apagamento**: isso já apagou o firmware MaixPy uma vez.
  Grave o modelo sempre pelo `.kfpkg` (`python board/flash_model.py`), que já traz o endereço certo.
- **Placa não responde** (nenhuma saída na serial): reinicie-a. Se continuar muda, regrave o firmware (isso pode apagar o que está na flash, como o kmodel e o `main.py`; depois repita as duas etapas de "Usar a placa"):
  `kflash -p COM5 -b 1500000 -B dan firmware\maixpy_v0.6.3_2_gd8901fd22.bin`
- **O kmodel precisa caber na memória junto com a câmera.** 224×160 α=0,5 usa 1,29 MB e funciona; 320×240 α=0,5 (2,76 MB) não carrega. Veja a seção 4 do relatório.
- O LCD colorido 320×240 não funcionou neste projeto (causa não diagnosticada); o display usado é o OLED.

## Problemas comuns

| Sintoma | O que fazer |
|---|---|
| `Nenhum adaptador USB-serial da K210 encontrado` | Confira o cabo (alguns só carregam), o driver CP210x e a porta no Gerenciador de Dispositivos; defina `K210_PORT`. |
| `PermissionError(13)` / `could not open port` | Outro programa está com a porta aberta. Feche-o. |
| `a placa não voltou ao REPL` | Aperte RST na placa e rode o script de novo. |
| Acentos viram `?` no terminal | Os scripts forçam UTF-8; use o Windows Terminal ou o PowerShell atual. |
| `ncc.exe` bloqueado pelo antivírus | Ele vem do release oficial do nncase (`kendryte/nncase`, v0.2.0-beta4) e o SHA256 é conferido pelo `tools/get_tools.py`. |
| `Permission denied` na porta (Linux) | Adicione o usuário ao grupo `dialout` e faça logout/login. No macOS use a porta `/dev/cu.*` (defina `K210_PORT`). |
| `pip` não acha o TensorFlow | Confirme que o Python é 3.12 de 64 bits (`python --version`, `python -c "import struct;print(struct.calcsize('P')*8)"`). |

## Status dos testes

Desenvolvido e testado em **Linux** com a placa real. **Não foi testado em Windows nem em macOS**: no Windows foi conferido que as dependências resolvem para Windows
(`uv pip compile --python-platform windows`) e que o código não usa caminhos nem comandos específicos do Linux (porta serial detectada por pyserial,
arquivos de texto em UTF-8, servidor da página sem arquivos temporários). Se algo falhar no Windows, anote a mensagem de erro completa.

## Dados e licenças

- **MaSTr1325:** Bovčon, Muhovič, Perš, Kristan, *The MaSTr1325 dataset for training deep USV obstacle detection models*, IROS 2019 (ViCoS, Univ. de Ljubljana). Não é redistribuído aqui; baixe com `data/get_mastr.py` e confira os termos de uso no site do dataset.
- **Firmware MaixPy** (`firmware/`): projeto Sipeed MaixPy, incluído só como cópia de recuperação; veja a licença do projeto original.
- **nncase / ncc:** baixado do release oficial do kendryte/nncase; não é redistribuído aqui.
- O código deste repositório está sob a licença **MIT** (arquivo [LICENSE](LICENSE)). Ela não cobre o firmware MaixPy, o MaSTr1325 nem o ncc, que mantêm as licenças originais.
