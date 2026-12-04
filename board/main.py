# main.py - segmentação marítima autônoma na K210 (MobileNetV1 a=0.5, 224x160, kmodel em 0x300000)
# Tudo roda na placa: câmera -> redimensiona -> KPU -> argmax -> sobreposição (LCD) + mapa/FPS na serial.
# Saída da rede: grade 10x14 (stride 16) com 3 classes: 0 obstáculo, 1 água, 2 céu.
import sensor, image, time, gc
import KPU as kpu

W, H, OW, OH = 224, 160, 14, 10
KMODEL_ADDR = 0x300000
COLORS = ((244, 114, 48), (37, 125, 224), (0, 184, 148))   # obstáculo, água, céu
LETTERS = "O~^"
CW, CH = 320 // OW, 240 // OH

USE_LCD = False   # o LCD colorido não está em uso; ligue (True) se houver um conectado e funcionando
HAS_LCD = False
if USE_LCD:
    try:
        import lcd
        lcd.init()
        HAS_LCD = True
    except Exception as e:
        HAS_LCD = False

task = kpu.load(KMODEL_ADDR)          # carrega o kmodel ANTES do sensor (o sensor usa a memória que sobra)
kpu.set_outputs(task, 0, OW, OH, 3)
sensor.reset()
sensor.set_pixformat(sensor.RGB565)
sensor.set_framesize(sensor.QVGA)
sensor.run(1)
sensor.skip_frames(time=1000)

# OLED SSD1306 128x64 (I2C, pyBase 01Studio: SCL=IO27, SDA=IO28). Opcional: sem OLED o programa segue normalmente.
# O objeto é criado no 1º quadro (criado no boot, logo após o sensor, o I2C não respondia) e recriado se der erro de I2C.
try:
    from oled import OLED
    HAS_OLED = True
except Exception as e:
    HAS_OLED = False
oled = None

N = OW * OH


def classify(v):
    """v: 3*OH*OW logits em ordem NCHW -> lista de classes por célula (argmax)."""
    out = []
    for i in range(N):
        a, b, c = v[i], v[N + i], v[2 * N + i]
        out.append(0 if (a >= b and a >= c) else (1 if b >= c else 2))
    return out


def draw_oled(cls, fps):
    global oled
    for _ in range(2):
        try:
            if oled is None:
                oled = OLED()
            o = oled
            o.clear()
            o.grid(cls, OW, OH)
            o.legend()
            cnt = [cls.count(k) * 100 // N for k in range(3)]
            o.text(62, 0, "FPS %.1f" % fps, 2)
            o.text(62, 16, "OBS %d%%" % cnt[0])
            o.text(62, 24, "AGU %d%%" % cnt[1])
            o.text(62, 32, "CEU %d%%" % cnt[2])
            o.show()
            return
        except OSError:
            oled = None   # recria o I2C e tenta de novo


t_prev = [0]


def step():
    show = sensor.snapshot()
    small = show.resize(W, H)
    small.pix_to_ai()
    v = kpu.forward(task, small)[:]
    del small
    cls = classify(v)
    fps = 1000.0 / time.ticks_diff(time.ticks_ms(), t_prev[0]) if t_prev[0] else 0.0
    t_prev[0] = time.ticks_ms()
    if HAS_LCD:   # sobreposição na imagem: ponto colorido por célula; contorno nas células de obstáculo
        for i in range(N):
            x, y = (i % OW) * CW, (i // OW) * CH
            c = cls[i]
            show.draw_rectangle(x + CW // 2 - 3, y + CH // 2 - 3, 6, 6, color=COLORS[c], fill=True)
            if c == 0:
                show.draw_rectangle(x, y, CW, CH, color=COLORS[0], thickness=2)
        show.draw_string(4, 4, "%.1f FPS" % fps, color=(255, 255, 255), scale=2)
        lcd.display(show)
    if HAS_OLED:
        draw_oled(cls, fps)
    return show, cls, fps


def ascii_map(cls):
    return "\n".join("".join(LETTERS[cls[r * OW + c]] for c in range(OW)) for r in range(OH))


# ---- loop ----
n = 0
while True:
    try:
        show, cls, fps = step()
        n += 1
        if n % 10 == 0:
            cnt = [cls.count(k) * 100 // N for k in range(3)]
            print("FPS %.2f | obstaculo %d%% agua %d%% ceu %d%%" % (fps, cnt[0], cnt[1], cnt[2]))
            if n % 50 == 0:
                print(ascii_map(cls))
        gc.collect()
    except KeyboardInterrupt:
        break
    except Exception as e:
        print("erro:", e)
        gc.collect()
