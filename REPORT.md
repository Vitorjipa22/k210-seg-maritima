# Relatório técnico: segmentação marítima com MobileNetV1 rodando na K210

Documento de **fatos** para servir de base a outro relatório (a narrativa fica com quem for escrever o texto final). Cada número cita o arquivo de onde veio. O que não foi medido está marcado como **não medido**. Os caminhos são relativos a `k210-seg/`.

---

## 1. Resumo

| Item | Valor |
|---|---|
| Tarefa | Segmentação semântica em 3 classes: obstáculo, água, céu |
| Dataset | MaSTr1325 (o mesmo usado para treinar a WaSR) |
| Modelo | MobileNetV1 α=0,5, entrada 224×160, saída em grade 10×14 (stride 16) |
| Treino | Keras/TensorFlow, 40 épocas (~642 s), melhor época: 23 (`train.log`) |
| mIoU de validação (float) | **0,9581** (`results/metrics.json`) |
| mIoU após quantização uint8 (kmodel, simulado) | **0,9573** (−0,08 ponto percentual) |
| Tamanho do `.kmodel` | 452 648 bytes |
| Memória de trabalho do kmodel | 1 290 240 bytes (≈1,29 MB) |
| Velocidade na K210 | ≈1,92 FPS sem OLED, ≈1,73 FPS com OLED |
| Onde roda | Tudo na K210: câmera → redução da imagem → KPU → argmax → OLED/serial |

Requisito do projeto: **todo o processamento de inferência acontece na K210**. O PC foi usado para treinar, converter e para visualização opcional.

---

## 2. Hardware e software

### 2.1 Hardware usado
- **Placa K210:** Sipeed M1 (firmware reporta `Sipeed_M1`), conectada por USB (conversor CP2104; porta `COMx` no Windows e `/dev/ttyUSB0` no Linux; 115200 baud).
- **Base:** 01Studio **pyBase** (placa de expansão com conectores de OLED, LCD, sensores).
- **Câmera:** sensor da placa, configurado em QVGA (320×240) RGB565.
- **Display final:** OLED 0,96" SSD1306, 128×64, monocromático, I2C. Ligado ao conector "OLED" da pyBase. Pinos da K210: **SCL = IO27, SDA = IO28**, endereço **0x3C** (confirmado por varredura I2C).
- **Sem cartão SD.** Os arquivos ficam na flash interna.

### 2.2 Arquitetura da K210 (dados gerais do chip, não medidos neste projeto)
- Dois núcleos RISC-V de 64 bits (CPU), até ~400 MHz.
- **KPU:** acelerador de redes neurais com convoluções e ativações em hardware. Pesos e ativações quantizados em **8 bits**.
- SRAM total de 8 MB: cerca de 6 MB de uso geral e cerca de 2 MB dedicados à IA (valores do datasheet do chip).
- Camadas que a KPU não aceita caem para a CPU (lento) ou não compilam. Por isso a rede foi mantida só com convoluções e ReLU.
- **Limites observados na prática neste projeto:**
  - Heap do MaixPy de apenas ~512 KB (a RAM do interpretador MicroPython).
  - A "memória de trabalho" do kmodel, informada pelo compilador, define se o modelo cabe junto com o sensor da câmera (ver tabela 4.3).

### 2.3 Software
| Componente | Versão |
|---|---|
| Firmware | MaixPy v0.6.3 (`v0.6.2-89-gd8901fd22`, build `Sipeed_M1`) |
| Formato do modelo | kmodel **V4** |
| Compilador | **nncase v0.2.0-beta4** (`ncc`). O K210 só é suportado nas versões 0.x do nncase. |
| Gravação | `kflash` (usando `-B dan`, `-b 1500000`) |
| Treino | Python 3.12, TensorFlow/Keras (CPU) |
| Execução do `ncc` | Linux: dentro de Docker (sem rede, `--cap-drop ALL`); Windows: `ncc.exe` direto. Ambos por `convert/to_kmodel.py` |

---

## 3. Dataset

- **MaSTr1325:** 1325 imagens de ambiente marítimo (resolução original 512×384) com máscaras de 3 classes mais uma região a ignorar (valor 4).
- **Mapeamento de rótulos** (`train_prepare.py`): 0 = obstáculo, 1 = água, 2 = céu, 4 → **255 (ignorar)**. O 255 não entra na loss nem nas métricas.
- **Divisão treino/validação:** treino = 1193 imagens, validação = **últimas 132 imagens** (10%), em **bloco contíguo**.
  - Motivo do bloco contíguo: quadros vizinhos são quase iguais.
  - **Ressalva:** mesmo assim a validação tende a ser **otimista**, porque há cenas parecidas entre treino e validação. As métricas não representam, por si só, o desempenho em um ambiente novo (ex.: uma piscina).
- **Desbalanceamento:** o obstáculo ocupa cerca de 8% dos pixels (comentário em `train.py`).
- O dataset original de 1325 imagens, as máscaras e o pré-processado ficam em `data/` (`mastr1325/`, `mastr_224x160.npz`).

---

## 4. Por que a imagem é reduzida (e para quanto)

Há **duas reduções** no projeto, e as duas têm motivos diferentes.

### 4.1 No treino: 512×384 → 224×160
- As imagens e as máscaras são redimensionadas **uma vez**, no preparo dos dados (`train_prepare.py`). As imagens usam interpolação bilinear. As **máscaras usam vizinho mais próximo** (*nearest*), para não criar valores de classe que não existem (média entre 0 e 2 daria 1, que é "água").
- O modelo treinado nessa resolução é exatamente o que vai para a placa: a entrada precisa ter o mesmo tamanho no treino e na inferência.

### 4.2 Na placa: câmera 320×240 → 224×160
A câmera entrega 320×240 (QVGA). Antes de entrar na KPU, o `main.py` faz `resize(224, 160)`. O motivo de não usar a imagem inteira:

1. **Memória (o motivo decisivo).** A memória de trabalho do kmodel cresce com a área da imagem. Ela precisa caber na RAM de IA **junto com os buffers da câmera**. Os valores medidos estão na tabela 4.3.
2. **Tempo de inferência.** O custo da rede é proporcional ao número de pixels de entrada. Menos pixels, menos operações na KPU, mais FPS. O `kpu.forward` já é o gargalo (≈477 ms por quadro).
3. **Estrutura da rede.** O modelo corta o MobileNet no bloco de stride 16, então largura e altura devem ser **múltiplos de 16**. 224×160 dá a grade 14×10 exata. 320×240 também seria múltiplo (20×15), mas não coube na memória.
4. **Pesos pré-treinados.** O MobileNet com pesos ImageNet foi treinado em 224×224 (resoluções próximas da ImageNet aproveitam melhor a inicialização).

### 4.3 Tabela de memória × resolução (medida com o `ncc` e na placa)
| Resolução | α | Memória de trabalho | Resultado na K210 |
|---|---|---|---|
| 320×240 | 0,5 | 2,76 MB | **Falha** no `kpu.load` (`SYSCALL Out of memory`) |
| 256×192 | 0,5 | 1,77 MB | Carrega e roda, mas **sem sobrar memória para o sensor** |
| **224×160** | **0,5** | **1,29 MB** | **Funciona junto com a câmera (escolhido)** |
| 320×240 | 0,25 | 1,61 MB | Carrega e roda (não escolhido; modelo menor, exigiria retreino) |

Fonte: notas do projeto (`k210-board-pitfalls.md`) e relatórios do `ncc`. O **tamanho do arquivo kmodel** é **o mesmo (452 648 B) para todas as resoluções com α=0,5**, porque os pesos não dependem da resolução. O que muda é a memória de **ativações** (trabalho). Para α=0,25 o arquivo tem 134 824 B.

### 4.4 Custos e consequências da redução
- A redução na placa é feita pela **CPU** (`image.resize`), então ela soma ao tempo de cada quadro (**custo exato não medido separadamente**).
- Perde-se detalhe: obstáculos pequenos e distantes podem sumir.
- A saída da rede é uma **grade grosseira de 10×14** (um valor por bloco de 16×16 pixels da entrada). Para exibir ou comparar com a máscara real, faz-se *upsample* (bilinear nos logits na avaliação; blocos replicados no OLED e no visualizador).
- Houve uma tentativa inicial em 256×192 (modelo arquivado em `archive_256x192/`, que não faz parte do repositório). Foi substituída por 224×160 porque 256×192 não deixava memória para o sensor, e só o 224×160 permitiu **tudo rodando na placa com câmera**.

---

## 5. Modelo

- **Backbone:** `tf.keras.applications.MobileNet` (MobileNetV1) com **α = 0,5**, pesos ImageNet, sem a parte de classificação (`model/build_model.py`).
- **α (multiplicador de largura):** reduz o número de canais de todas as camadas. O custo cai aproximadamente com α². Com α=0,5, o custo é cerca de 1/4 do original.
- **Ponto de corte:** a saída da camada `conv_pw_11_relu` (**stride 16**, antes do último stride-2). Isso reduz o custo e deixa a saída com a resolução 1/16 da entrada.
- **Cabeça:** `Conv2D` 1×1 → **3 canais** (logits de obstáculo, água, céu), sem ativação.
- **Fora da rede (CPU da K210 ou do PC):** apenas o `argmax` por célula. Não há decoder, concatenação ou *upsample* dentro do modelo, para só usar operações que a KPU acelera.
- **Entrada:** 224×160×3, normalizada em [−1, 1] (`x / 127,5 − 1`; no `ncc`, `--input-mean 0.5 --input-std 0.5`).
- **Saída:** tensor 10×14×3 (na placa, ordem NCHW: 3×10×14).
- **Tamanho:** float32 em TFLite ≈ 1,67 MB (`model/trained.tflite`); kmodel quantizado ≈ 0,45 MB.
- **Semente fixa na cabeça** (`set_random_seed(0)`): sem isso, builds diferentes geram cabeças diferentes, e o TFLite de referência e o kmodel deixam de corresponder (cosseno −0,36 em um teste).

---

### 5.1 Tipos de camada da MobileNetV1
| Camada | Função |
|---|---|
| Convolução padrão 3×3 | Só a primeira (`conv1`, stride 2): 3 canais (RGB) → 32×α canais |
| Convolução *depthwise* 3×3 | Filtra cada canal separadamente, sem misturar canais (stride 1 ou 2) |
| Convolução *pointwise* 1×1 | Mistura os canais e muda a quantidade deles |
| *Batch normalization* | Após cada convolução; o `ncc` a funde na convolução anterior na conversão |
| ReLU6 | Ativação `min(max(x,0),6)`, após cada convolução |

- **Estrutura:** `conv1` + **13 blocos separáveis**, cada um `depthwise 3×3 → BN → ReLU6 → pointwise 1×1 → BN → ReLU6`. Separar assim custa de 8 a 9 vezes menos que uma convolução 3×3 normal. A versão para ImageNet termina com *average pooling*, camada densa e *softmax*, que **não são usados** aqui.
- **Strides 2:** na `conv1` e nos blocos 2, 4, 6 e 12 (`conv_dw_2`, `_4`, `_6`, `_12`).
- **No nosso modelo (α=0,5):** `conv1` e blocos 1 a 11, parando em `conv_pw_11_relu` (stride 16, 256 canais = 512×0,5, grade 10×14 na entrada 224×160). Os blocos 12 e 13 e a classificação foram cortados; entra a convolução 1×1 `seg_head` (3 canais, sem ativação).
- **Nomes no Keras:** `Conv2D`, `DepthwiseConv2D`, `BatchNormalization`, `ReLU(6)`, `ZeroPadding2D`. O padding nos blocos de stride 2 evita *pad* assimétrico inserido pelo `ncc`.

### 5.2 Por que a MobileNet tem o α (*width multiplier*)
- O α **troca precisão por velocidade e tamanho com um único número**, sem redesenhar a rede. Ele multiplica o número de canais de **todas** as camadas (α=0,5: 32 → 16 canais na primeira camada, 512 → 256 nos blocos centrais).
- O custo de uma convolução 1×1 é proporcional a `canais_entrada × canais_saída`; como os dois são multiplicados por α, o custo cai com **α²** (α=0,5 ≈ 1/4 das operações e dos parâmetros). Valores típicos: 1,0, 0,75, 0,5, 0,25.
- A MobileNet foi feita para celulares e microcontroladores, cada um com um orçamento diferente de memória e tempo; o α permite usar a mesma arquitetura em todos. Existe também o multiplicador de resolução da entrada (ρ).
- **Neste projeto:** α=0,5 foi o que coube na K210 (kmodel de 452 648 B; memória de trabalho de 1,29 MB em 224×160). Para comparação, α=0,25 em 320×240 ocupou 1,61 MB de trabalho e o arquivo ficou com 134 824 B.
- **Custo do α menor:** menos capacidade de representação e, em geral, menor precisão. Aqui só foi treinado α=0,5, então o efeito de outros valores **não foi medido**. Reduzir o α para ganhar FPS é uma opção **não testada**.

## 6. Treino

Configuração (`train.py`):
| Parâmetro | Valor |
|---|---|
| Épocas | 40 |
| Batch | 16 |
| Otimizador | Adam, taxa 5e-4 com decaimento cosseno (final = 2% do inicial) |
| Loss | Entropia cruzada ponderada, pesos **[3, 1, 1]** (obstáculo, água, céu), ignorando o rótulo 255 |
| Upsample na loss | Os logits 10×14 são ampliados (bilinear) para 160×224 antes da loss, para comparar com a máscara em resolução cheia |
| Aumento de dados | Espelhamento horizontal, recorte aleatório (escala 0,7–1,0), brilho, contraste, saturação |
| Hardware | CPU (para não travar o PC), ~642 s no total |

Resultados do `train.log`:
| Época | loss (treino) | loss (val) | mIoU val | IoU obstáculo / água / céu | acurácia de pixel |
|---|---|---|---|---|---|
| 1 | 0,1786 | 0,1335 | 0,9255 | 0,819 / 0,976 / 0,982 | 0,9836 |
| **23 (melhor)** | 0,0289 | 0,0329 | **0,9581** | 0,895 / 0,987 / 0,993 | 0,9914 |
| 40 (última) | 0,0263 | 0,0323 | 0,9534 | 0,883 / 0,986 / 0,992 | 0,9903 |

- Os pesos usados são os da **época 23** (`model/best.weights.h5`), escolhida pelo maior mIoU de validação.
- Curvas de loss por época e IoU por classe: `results/01_treino.png`.
- Observação: após a época 23 o mIoU de validação oscila e cai levemente (0,9581 → 0,9534), enquanto a loss de treino continua caindo. A diferença é pequena e **não foi investigada** como possível início de sobreajuste.

---

### 6.1 Por que as métricas e a loss já começam boas
Na época 1, o mIoU de validação já é 0,9255 (IoU 0,819 / 0,976 / 0,982) e a loss de validação é 0,1335. Quatro fatores prováveis explicam isso (explicação, não medição; o controle sem ImageNet está em 6.2):
1. **Água e céu são fáceis e ocupam a maior parte da imagem.** São 3 classes e água + céu somam cerca de 92% dos pixels (obstáculo, cerca de 8%). No fim da época 1, o IoU de água (0,976) e de céu (0,982) já está alto, e eles puxam o mIoU, que é a média das 3 classes.
2. **Backbone pré-treinado no ImageNet.** Os filtros de bordas, texturas e formas já existem; só a cabeça 1×1 (`seg_head`) começa aleatória.
3. **A "época 1" já tem 74 atualizações.** São 1193 imagens com batch 16 (74 passos do Adam, taxa 5e-4) por época. Os valores da época 1 são medidos depois desses passos, e não no ponto de partida. A loss de treino da época 1 (0,1786) é a **média da época inteira**, incluindo os primeiros passos; a de validação (0,1335) é medida só no fim. Ambas ainda são ~5 vezes a final (0,026 e 0,032).
4. **Validação otimista.** As 132 imagens são um bloco separado do final do dataset, mas vêm das mesmas cenas e vídeos do treino (seção 3).

**O que não começou bom:** o IoU do obstáculo (0,819 na época 1, ~0,89 no melhor ponto, oscilando entre ~0,81 e ~0,90) é a classe difícil e a que mais separa um modelo bom de um ruim. Portanto, as métricas altas **não** significam que o problema seja trivial: refletem classes grandes e fáceis, transferência do ImageNet e uma validação parecida com o treino. O número mais honesto do projeto é o IoU do obstáculo, e o desempenho em água de outro tipo (piscina) não foi medido.

### 6.2 Experimento de controle: pesos iniciando do zero (sem ImageNet)
Para testar a explicação de 6.1, o mesmo treino foi repetido **sem pesos pré-treinados** (`INIT_WEIGHTS=none`, `train.py`): mesmos dados, mesma divisão, mesmos hiperparâmetros, 40 épocas, mesma semente da cabeça. Log em `train_scratch.log`; pesos em `model/scratch.weights.h5` (não usados na placa; não fazem parte do repositório). Conversão do controle (só no PC, **não foi executado na placa**; `eval_controle.py`, `results/metrics_controle_conversao.json`, figuras `08_degradacao_controle.png` e `09_exemplos_controle.png`), mesmo ncc e mesma calibração do modelo final, simulador `ncc infer` nas 132 imagens de validação:

| Estágio | mIoU com ImageNet | mIoU do zero |
|---|---|---|
| Keras float32 | 0,9581 | 0,9139 |
| kmodel uint8 (simulado) | 0,9573 | 0,9242 |

No controle, a quantização *subiu* o mIoU em 1,03 p.p. (obstáculo +2,51 p.p.), contra −0,08 p.p. no modelo final. Com uma execução e 132 imagens, não se deve interpretar isso como ganho real da quantização; é variação da quantização em um modelo menos confiante nas bordas. Concordância de pixels kmodel×float: 99,21%. Observação do `ncc compile`: o modelo final avisa `Conv2D_1` e `Conv2D_5` com "Fallback to float conv2d due to weights divergence" e usa 1 290 240 B de memória de trabalho; o controle não teve esse aviso e usou 573 440 B. A causa da diferença de memória não foi investigada (o experimento com outro limiar de quantização não rodou, pois `to_kmodel.py` não expõe essa opção).

Gráfico comparativo: `results/07_controle_sem_imagenet.png` (perda de validação em escala log, mIoU e IoU do obstáculo por época, com e sem ImageNet); números: `results/metrics_controle.json`; ambos gerados por `plot_controle.py`.

| | Com ImageNet (modelo final) | Do zero (controle) |
|---|---|---|
| mIoU de validação na época 1 | 0,9255 | **0,1713** |
| Primeira época com mIoU ≥ 0,90 | 1 | 9 |
| Primeira época com mIoU ≥ 0,95 | 4 | nunca |
| Melhor mIoU (época) | **0,9581** (23) | 0,9139 (27) |
| IoU obstáculo / água / céu no melhor ponto | 0,895 / 0,987 / 0,993 | 0,786 / 0,968 / 0,987 |
| Acurácia de pixel no melhor ponto | 0,9914 | 0,9809 |
| mIoU na época 40 | 0,9534 | 0,9016 |
| Tempo de treino (40 épocas, CPU) | 642 s | 703 s (4 threads, outras tarefas em paralelo; não comparável) |

O que o experimento mostra:
- **Nas épocas 1 a 5 o controle prevê só "céu"** (mIoU 0,1713, IoU de céu 0,514, ou seja, a fração de pixels de céu; obstáculo e água com IoU 0). A loss de validação fica acima de 1 nessas épocas. Na época 6 começa a prever água e, na época 8, o mIoU já é 0,892. A causa desse "degrau" **não foi investigada** (uma hipótese é a estatística de *batch normalization* ainda não ajustada na avaliação; não verificada).
- **O ImageNet explica o início instantâneo e a diferença no obstáculo.** Com ImageNet o mIoU já é 0,9255 na época 1. Do zero, o obstáculo fica ~11 pontos percentuais abaixo (0,786 contra 0,895); água e céu ficam a ~1 pp.
- **Mas não explica o nível alto.** Mesmo do zero, em 8 épocas o modelo chega a mIoU 0,89 e termina perto de 0,91. Isso é coerente com os fatores 1 e 4 de 6.1: água e céu são classes grandes e fáceis, e a validação é parecida com o treino. Portanto, as métricas altas não dependem só da transferência do ImageNet.
- **Ressalvas:** é **uma única execução** (uma semente), sem ajuste de hiperparâmetros para o treino do zero (taxa de aprendizado, número de épocas). Um treino mais longo ou com outra taxa pode fechar parte da diferença. A comparação vale para este orçamento de 40 épocas.

## 7. Pipeline de conversão (Keras → K210)

```
Keras (pesos da época 23)
  └─ export_trained.py ──► model/trained.tflite   (float32, sem quantização)
                           data/calib_mastr/       (200 imagens de calibração 224×160, PNG, tiradas do conjunto de treino)
  └─ convert/to_kmodel.py (ncc; Docker no Linux, ncc.exe no Windows)
         ncc compile ... -i tflite -o kmodel -t k210 \
             --dataset data/calib --input-mean 0.5 --input-std 0.5 --inference-type uint8
                       ──► model/trained.kmodel    (V4, 452 648 B)
  └─ convert/make_kfpkg.py ──► model/trained.kfpkg
  └─ kflash (via .kfpkg, endereço 0x300000) ──► flash da K210
```

Pontos importantes:
- **Quantização pós-treino (PTQ) feita só no `ncc`**, com as 200 imagens de calibração do próprio MaSTr1325. O TFLite é exportado em float32 (um TFLite já quantizado gera erro de operação `DEQUANTIZE` não suportada).
- O `ncc infer` é um **simulador no PC**. **Os tempos dele não são tempos da placa.**
- **kflash:** na versão instalada, `-A` significa **endereço de apagamento**, e não de gravação. Usar um `.kmodel` como firmware comum sobrescreveu o MaixPy uma vez (a placa ficou muda e foi regravada). O kmodel deve ser gravado por um **`.kfpkg`** (zip com `flash-list.json`, endereço **0x300000**).
- `ncc` roda em **Docker isolado** (sem rede, sem capacidades), por segurança, ao executar um binário baixado.

---

### 7.1 Método de quantização
- **Quantização pós-treino (PTQ) para uint8**, feita só pelo `ncc` (nncase v0.2.0-beta4). **Não houve** treino consciente da quantização (QAT).
- **Passos:** (1) treino e TFLite em float32, sem quantização no Keras nem no TFLite (um TFLite já quantizado dá erro na operação `DEQUANTIZE`); (2) calibração: o `ncc` passa as **200 imagens** de `--dataset` (conjunto de treino, 224×160, PNG) pela rede em float e mede a faixa de valores de cada camada; (3) conversão para 8 bits com `--inference-type uint8`, com escala e deslocamento calculados a partir dessa faixa (granularidade, por tensor ou por canal, não verificada); (4) entrada normalizada com `--input-mean 0.5 --input-std 0.5` (igual ao treino, pixel/127,5 − 1).
- **Efeito medido:** mIoU 0,9581 → 0,9573 (−0,08 pp), obstáculo 0,8945 → 0,8924, concordância de pixel kmodel vs. float de 99,77% (seção 8.1). Na placa, em 12 imagens, concordância de 99,2% por célula com o float (seção 8.2).
- **Opções do `ncc` (da ajuda `ncc -h`):** o método de calibração padrão é **`no_clip`** (faixa de valores de cada camada medida sem cortar extremos; a alternativa é `l2`), e foi o usado, porque nenhuma opção de quantização foi alterada. Também ficaram nos padrões `--weights-quantize-threshold 64` e `--output-quantize-threshold 1024`, limiares que decidem se uma operação é quantizada conforme a faixa de seus pesos e o tamanho da saída.
- **Não verificado:** a granularidade da escala (por tensor ou por canal) e se alguma camada ficou fora da KPU ou em outra precisão por causa desses limiares. O código do `ncc` não foi lido e o relatório do compilador não detalha isso. Outro método de calibração (`l2`) **não foi testado**.
- **Reprodutibilidade:** recompilar `model/trained.tflite` com `data/calib_mastr` (`python convert/to_kmodel.py`) gera um kmodel que difere do `model/trained.kmodel` gravado na placa em **36 de 452 648 bytes**, em posições regulares com valores 48/96/192 (aparente preenchimento sem significado, não pesos). Rodando o `ncc infer` nas mesmas 4 imagens de validação, as saídas dos dois modelos são **idênticas bit a bit**. Ou seja, o resultado é funcionalmente equivalente nessa amostra de 4 imagens, mas **não é idêntico byte a byte**, e a equivalência não foi verificada nas 132 imagens nem na placa.

## 8. Resultados

### 8.0 O que é o mIoU
- **IoU** de uma classe = pixels certos da classe (interseção) / pixels previstos **ou** reais da classe (união). 1,0 = previsão idêntica à máscara; 0 = nenhuma sobreposição. Prever a mais ou a menos reduz o IoU.
- **mIoU** (*mean Intersection over Union*) = média simples do IoU das 3 classes: (0,8945 + 0,9872 + 0,9925) / 3 = **0,9581**. Pixels "ignorar" (255) não entram na conta.
- **Por que não só a acurácia de pixel:** o obstáculo ocupa cerca de 8% da imagem; um modelo que nunca previsse obstáculo ainda acertaria ~92% dos pixels. A acurácia de pixel aqui é 0,991, mas o IoU do obstáculo (0,89) mostra que é a classe mais difícil.

### 8.1 Métricas na validação (132 imagens) — `results/metrics.json`
| Versão do modelo | mIoU | IoU obstáculo | IoU água | IoU céu | Acurácia de pixel |
|---|---|---|---|---|---|
| Keras float32 | 0,9581 | 0,8945 | 0,9872 | 0,9925 | 0,9914 |
| TFLite float32 | 0,9581 | 0,8945 | 0,9872 | 0,9925 | 0,9914 |
| kmodel uint8 (simulado no PC com o `ncc`) | 0,9573 | 0,8924 | 0,9868 | 0,9927 | 0,9912 |

- **Degradação pela quantização:** −0,08 ponto percentual de mIoU (0,9581 → 0,9573). O obstáculo é a classe mais sensível (−0,2 pp).
- **Concordância de pixel** entre o kmodel e o float: **99,77%**.
- Keras e TFLite são idênticos (a conversão para TFLite não altera nada).
- A classe **obstáculo** é a mais difícil (IoU ≈ 0,89), enquanto água e céu passam de 0,98.

### 8.2 Execução real na K210 (hardware), amostra pequena
Foram executadas **12 imagens de validação** na placa (`hw_eval.py`, `results/logits_k210.npz`), uma por vez, enviando o JPEG para a flash e passando pela KPU. Comparação por célula da grade 10×14 (cálculo feito sobre essas 12):
| Comparação | Concordância de classe (argmax) |
|---|---|
| K210 vs. kmodel simulado no PC | 99,70% |
| K210 vs. TFLite float | 99,23% |
| kmodel simulado vs. float (mesmas 12) | 99,52% |

- A maior diferença absoluta entre logits K210 e simulador foi de 5,41 (em escala de logit, sem normalização); o que importa para a classe é o argmax.
- **Limitação:** são apenas 12 imagens (9% da validação). As métricas completas de mIoU **na placa** (as 132 imagens) **não foram medidas**.

### 8.3 Figuras (pasta `results/`)
| Arquivo | O que mostra |
|---|---|
| `01_treino.png` | Dois painéis: perda (treino e validação) por época e IoU de obstáculo, água, céu e mIoU por época, com o melhor mIoU (0,958) marcado na época 23. O IoU de obstáculo oscila entre ~0,81 e ~0,90; água e céu ficam acima de 0,97. Depois da época 23 o mIoU oscila perto de 0,95 sem melhorar. Gráfico conferido visualmente. A acurácia de pixel só está no `train.log` |
| `02_degradacao.png` | Métricas por versão do modelo (float, TFLite, kmodel quantizado) |
| `03_exemplos.png` | Exemplos de imagens com a máscara real e a prevista |
| `08_degradacao_controle.png` | Keras float → kmodel uint8 (simulado), com e sem ImageNet; simulador, não a placa |
| `09_exemplos_controle.png` | Mesmas imagens de validação: máscara real, modelo final e controle (kmodel simulado) |
| `07_controle_sem_imagenet.png` | Comparação do treino com ImageNet e do controle sem pré-treino: perda de validação (log), mIoU e IoU do obstáculo por época; melhores pontos marcados. Uma execução de cada. Figura conferida visualmente |
| `04_piores_casos.png` | As 6 piores imagens de validação, escolhidas pelo mIoU da imagem **no modelo Keras float (PC)**. Colunas Keras float32 e kmodel simulado: calculadas no PC. Coluna "K210 (hardware)": só aparece nas imagens que estão entre as 12 rodadas na placa; nas demais fica vazia. A figura é montada no PC pelo `make_figures.py` e **não foi gerada inteira na K210** (número de piores com coluna da K210 preenchida: **não conferido**) |
| `06_simulacao_camera.png` | Imagens do dataset injetadas no lugar do quadro da câmera, com o resultado calculado **na K210** (grade 10×14), mostrando também os milissegundos do `forward` |
| `cam/teste1_overlay.png` | Foto tirada com a câmera real da placa e o resultado sobreposto |

(Confira cada figura visualmente antes de citá-la, pois as descrições acima vêm do propósito dos scripts `make_figures.py`, `plot_training.py`, `sim_camera.py` e `show_cam.py`.)

---

## 9. Execução autônoma na K210

Programa de boot `board/main.py` (instalado em `/flash/main.py`), com o driver `board/oled.py` (`/flash/oled.py`).

Fluxo por quadro:
```
sensor.snapshot()            # 320×240 RGB565
 → show.resize(224, 160)     # redução na CPU
 → small.pix_to_ai()         # prepara para a KPU
 → kpu.forward(task, small)  # inferência na KPU → logits 3×10×14
 → classify()                # argmax por célula (CPU) → 140 classes
 → OLED + serial             # mapa, FPS, porcentagens
```

- **Ordem de inicialização importa:** `kpu.load` **antes** do `sensor.reset()`, porque o sensor usa a memória que sobra depois do modelo.
- `kpu.set_outputs(task, 0, 14, 10, 3)` é obrigatório antes do `forward`.
- **Desempenho:** ≈1,92 FPS sem OLED, ≈1,73 FPS com OLED (o desenho no OLED custa cerca de 60 ms por quadro). O `kpu.forward` ocupa ≈477 ms por quadro e é o gargalo.
- **Saídas:**
  - **OLED 128×64:** mapa 14×10 em blocos de 4×4 pixels (obstáculo = cheio, água = xadrez, céu = vazio), FPS e porcentagem de cada classe. A atualização completa da tela leva ≈29 ms (medida).
  - **Serial:** a cada 10 quadros, `FPS x | obstaculo a% agua b% ceu c%`; a cada 50, mapa em ASCII.
- **Autonomia:** ao ligar, o `main.py` sobe sozinho. O `main.py` de fábrica está guardado em `board/main_original_backup.py`.
- **Visualização no PC (opcional):** `viewer.py` retoma o laço via REPL e envia pela serial a grade de classes e uma miniatura 80×60 (a 115200 baud só cabem esses dados), servindo uma página local em `http://127.0.0.1:8765/`. Isso **não faz parte da inferência**: ela continua na placa.
- **Simulação de câmera:** `sim_camera.py` injeta imagens da validação no lugar do quadro da câmera, usando o mesmo código da placa.

---

## 10. Problemas encontrados e como foram resolvidos

| Problema | Causa | Solução |
|---|---|---|
| Placa sem resposta após gravar o modelo | `kflash -A` é endereço de **apagamento**; sobrescreveu o MaixPy em 0x0 | Regravar o firmware; gravar kmodels via `.kfpkg` em 0x300000 |
| `Out of memory` no `kpu.load` | kmodel 320×240 α=0,5 pede 2,76 MB de memória de trabalho | Reduzir a entrada para 224×160 (1,29 MB) |
| Câmera falhava junto com o modelo 256×192 | Faltava memória para os buffers do sensor | Carregar o modelo antes do sensor e usar 224×160 |
| `pix_to_ai is NULL`, `ERR_OUTPUTS_SET` | Faltava `pix_to_ai()` e `kpu.set_outputs` | Chamar os dois antes do `forward` |
| `MemoryError` ao enviar arquivos | Heap de 512 KB fragmentado | Envio em blocos pequenos com `gc.collect()` |
| Saída do TFLite ≠ kmodel (cosseno −0,36) | Cabeça com pesos aleatórios diferentes em cada build | Fixar a semente (`set_random_seed(0)`) |
| Saída toda zero em teste | Modelo com pesos aleatórios | Usar backbone ImageNet |
| Primeira foto salva ficava pela metade | A primeira `img.save()` da sessão grava imagem incompleta | Fazer um *save* descartável antes |
| Placa travada após falta de memória | OOM derrubou o MicroPython | Reset por RTS (DTR baixo, RTS alto por 0,3 s) |
| OLED dava `EIO` a cada quadro | O objeto I2C criado no boot (logo após o sensor) não funcionava; um criado depois funcionava (causa exata **não encontrada**) | Criar o OLED no primeiro quadro e recriá-lo em caso de erro |
| LCD colorido 320×240 não funcionou | Tela branca ligada direto na placa; preta pela pyBase; a USB caiu durante testes com o LCD | **Abandonado.** Display final: OLED. Causa **não diagnosticada** (suspeitas: flat, conector, alimentação) |

---

## 11. Limitações e trabalho futuro

- **Domínio:** o MaSTr1325 é de ambiente marítimo. Piscina ou outra água **não foi validada**; espera-se queda de desempenho por diferença de domínio. Seria preciso testar com imagens reais e, se necessário, ajustar (*fine-tuning*) com fotos do ambiente-alvo.
- **Validação otimista:** divisão por blocos mitiga, mas não elimina a semelhança entre cenas de treino e validação.
- **Hardware:** as métricas completas só foram calculadas no PC (float e kmodel simulado). Na placa, só 12 imagens foram comparadas.
- **FPS baixo (~1,7):** gargalo na KPU (≈477 ms). Opções, **não testadas**: α=0,25, resolução menor, poda estruturada de canais (múltiplos de 8/16) com ajuste fino. Poda não estruturada não ajuda na KPU.
- **Resolução da saída:** grade 10×14 (stride 16). Detalhes finos de obstáculos pequenos se perdem.
- **Display:** apenas OLED monocromático; sem imagem colorida na própria placa.
- **Dados não medidos:** tempo da redução (`resize`) separado do `forward`; consumo de energia; métricas por imagem na placa.

---

## 12. Apêndice

### 12.1 Estrutura do repositório
```
k210-seg/
├─ README.md, requirements.txt, k210util.py    instalação, dependências, utilidades (porta serial, UTF-8)
├─ cfg.py                    resolução (224×160), caminho do .npz
├─ train_prepare.py          prepara o MaSTr1325 (redução, rótulos, split)
├─ train.py                  treino em Keras (INIT_WEIGHTS=none = controle sem ImageNet)
├─ export_trained.py         pesos → trained.tflite + imagens de calibração
├─ eval_common.py, eval_float.py, eval_kmodel.py   métricas (float, kmodel simulado)
├─ hw_eval.py                executa imagens de validação na K210
├─ make_figures.py, plot_training.py, plot_controle.py   figuras (treino; comparação com/sem ImageNet)
├─ sim_camera.py                                   simulação de câmera (imagens do dataset no lugar da câmera)
├─ viewer.py                 página local: câmera (stream) ou imagem enviada, processadas na K210
├─ model/                    build_model.py, best.weights.h5, trained.{tflite,kmodel,kfpkg}
├─ convert/                  to_kmodel.py (ncc), make_kfpkg.py, safe_unzip.py
├─ board/                    main.py, oled.py, install.py, flash_model.py, testes e backup do main original
├─ firmware/                 firmware MaixPy v0.6.3 (para regravar a placa se preciso) e SHA256SUMS
├─ tools/get_tools.py        baixa o ncc (Windows/Linux) com verificação de SHA256
├─ data/get_mastr.py         baixa o MaSTr1325; data/calib_mastr/ = 200 imagens de calibração
├─ results/                  figuras, métricas e logits
├─ docs/                     foto da montagem de hardware
├─ train.log, train_scratch.log                    logs dos dois treinos
└─ REPORT.md                 este relatório
```
Não fazem parte do repositório: o dataset, os `.npz` derivados, o `ncc` baixado, o ambiente virtual, os testes iniciais de viabilidade (kmodels de outras resoluções) e a tentativa em 256×192.

### 12.2 Reproduzir (Windows PowerShell; no Linux troque `.venv\Scripts\activate` por `source .venv/bin/activate`)
```powershell
py -3.12 -m venv .venv ; .venv\Scripts\activate ; pip install -r requirements.txt
python data/get_mastr.py                # baixa o MaSTr1325 (confere SHA256)
python train_prepare.py                 # gera data/mastr_224x160.npz
python train.py 40                      # treina; salva model/best.weights.h5; log no terminal (redirecione para train.log)
python export_trained.py                # model/trained.tflite + data/calib_mastr/
python tools/get_tools.py               # baixa o ncc
python convert/to_kmodel.py             # kmodel + kfpkg (Windows: ncc.exe; Linux: Docker)
python board/flash_model.py             # grava o .kfpkg na flash da K210 (0x300000)
python board/install.py                 # grava main.py e oled.py na placa e confere por leitura
python viewer.py                        # abre http://127.0.0.1:8765/
```
A porta serial é detectada sozinha; se houver mais de uma candidata, defina `K210_PORT` (`$env:K210_PORT='COM5'`). Veja o `README.md` para o passo a passo e a solução de problemas. Nada disso foi testado em um Windows de verdade: só foi conferido que o `requirements.txt` resolve para Windows e que o código não depende de caminhos nem de comandos específicos do Linux.

### 12.3 Arquivos-fonte dos números
| Dado | Arquivo |
|---|---|
| Métricas float/TFLite/kmodel | `results/metrics.json`, `results/metrics_float.json` |
| Treino por época | `train.log` |
| Logits no PC (float, kmodel) | `results/logits_float.npz`, `results/logits_kmodel.npz` |
| Logits na K210 (12 imagens) | `results/logits_k210.npz` |
| Tamanhos de kmodel/TFLite | `model/*.kmodel`, `model/*.tflite` |
| Armadilhas da placa | memória do projeto (`k210-board-pitfalls.md`) |
