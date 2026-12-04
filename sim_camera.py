"""Injeta imagens do MaSTr1325 no lugar do quadro da câmera da K210 e mostra o resultado calculado NA placa.
Fluxo na placa (igual ao main.py, só trocando sensor.snapshot() por um quadro 320x240 vindo do arquivo):
  quadro 320x240 -> resize(224,160) -> pix_to_ai -> kpu.forward -> classify (argmax 10x14)
Uso: python sim_camera.py [idx_val ...]   (índices na validação 0..131)  -> results/06_simulacao_camera.png"""
import base64, glob, io, re, sys, time
import numpy as np, serial, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from PIL import Image
import k210util
from cfg import OW, OH

ids = [int(a) for a in sys.argv[1:]] or [0, 64, 107, 128]
ims = sorted(glob.glob("data/mastr1325/images/*.jpg"))[-132:]
s = k210util.open_serial(timeout=1)
def paste(code, until, timeout=90):
    s.write(b"\x03"); time.sleep(.2); s.reset_input_buffer(); s.write(b"\x05"); time.sleep(.2)
    for l in code.splitlines(): s.write(l.encode() + b"\r\n"); time.sleep(0.02)
    s.write(b"\x04"); buf = b""; end = time.time() + timeout
    while time.time() < end and until.encode() not in buf and b"Error" not in buf: buf += s.read(4096)
    return buf.decode(errors="replace")
s.dtr = False; s.rts = True; time.sleep(.3); s.rts = False; time.sleep(10)      # boot: o main.py já carrega kmodel + sensor
for _ in range(6): s.write(b"\x03"); time.sleep(.3)
time.sleep(1); s.reset_input_buffer()
paste("import ubinascii\nprint('PRONTO', 'task' in dir(), 'classify' in dir())", "PRONTO")
CLS = ["obstáculo", "água", "céu"]; COL = np.array([(244, 114, 48), (37, 125, 224), (0, 184, 148)], np.float32)
rows = []
for i in ids:
    p = ims[i]; frame = Image.open(p).convert("RGB").resize((320, 240), Image.LANCZOS)
    b = io.BytesIO(); frame.save(b, "JPEG", quality=95); b64 = base64.b64encode(b.getvalue()).decode()
    paste("import gc\ngc.collect()\nf = open('/flash/sim.jpg', 'wb')\nprint('OPEN')", "OPEN\r\n>>>")
    for k in range(0, len(b64), 2400):
        paste("".join("f.write(ubinascii.a2b_base64('%s'))\n" % b64[j:j + 480] for j in range(k, min(k + 2400, len(b64)), 480)) + "gc.collect()\nprint('W')", "W\r\n>>>")
    paste("f.close()\ngc.collect()\nprint('UP')", "UP\r\n>>>")
    r = paste("""show = image.Image('/flash/sim.jpg')
small = show.resize(W, H)
small.pix_to_ai()
t = time.ticks_ms()
v = kpu.forward(task, small)[:]
dt = time.ticks_diff(time.ticks_ms(), t)
del small, show
cls = classify(v)
gc.collect()
print('RES', dt, ''.join(str(c) for c in cls))
print('FIM')""", "FIM\r\n>>>")
    m = re.search(r"^RES (\d+) ([012]+)", r, re.M)
    if not m or len(m.group(2)) != OW * OH: print("falha em", i, r[-300:]); continue
    grid = np.array(list(map(int, m.group(2)))).reshape(OH, OW)
    gt = np.asarray(Image.open(p.replace("images", "masks").replace(".jpg", "m.png")).resize((320, 240), Image.NEAREST)); gt = np.where(gt == 4, 255, np.minimum(gt, 2))
    up = np.kron(grid, np.ones((240 // OH, 320 // OW), np.int64)); up = np.pad(up, ((0, 240 - up.shape[0]), (0, 320 - up.shape[1])), mode="edge")
    v_ = gt != 255; acc = float((up[v_] == gt[v_]).mean())
    iou = [float(((up == c) & (gt == c) & v_).sum() / max(1, ((up == c) | (gt == c))[v_].sum())) for c in range(3)]
    rows.append((i, np.asarray(frame), gt, up, int(m.group(1)), acc, iou)); print(f"val #{i}: K210 {m.group(1)} ms, acurácia de pixel {acc:.3f}, IoU {np.round(iou, 3)}", flush=True)
paste("import os\nos.remove('/flash/sim.jpg')\nprint('RM')", "RM\r\n>>>")
s.dtr = False; s.rts = True; time.sleep(.3); s.rts = False       # devolve a placa ao main.py instalado

def over(x, m):
    c = np.zeros(x.shape, np.float32)
    for k in range(3): c[m == k] = COL[k]
    c[m == 255] = (156, 156, 156)
    return (0.45 * x + 0.55 * c).astype(np.uint8)
fig, ax = plt.subplots(len(rows), 3, figsize=(10.5, 2.6 * len(rows) + 0.6), facecolor="white")
ax = np.atleast_2d(ax)
for r, (i, x, gt, up, ms, acc, iou) in enumerate(rows):
    for c, (img, t) in enumerate([(x, "quadro enviado (320×240)"), (over(x, gt), "máscara real"), (over(x, up), "resultado calculado na K210 (grade 10×14)")]):
        ax[r, c].imshow(img); ax[r, c].axis("off")
        if r == 0: ax[r, c].set_title(t, fontsize=10, fontweight="bold", color="#191919")
    ax[r, 2].text(2, 236, f"val #{i} · {ms} ms · acc {acc:.2f} · IoU obst {iou[0]:.2f}", color="white", fontsize=8, va="bottom", bbox=dict(fc="black", alpha=0.55, pad=1.5, lw=0))
fig.legend(handles=[Patch(color=np.array(COL[k]) / 255, label=CLS[k]) for k in range(3)] + [Patch(color="#9c9c9c", label="ignorar")], loc="lower center", ncol=4, frameon=False, fontsize=10)
fig.suptitle("Imagens do MaSTr1325 injetadas no lugar do quadro da câmera · MobileNetV1 α=0.5 224×160 na K210", x=0.01, ha="left", fontsize=9.5, color="#666666")
fig.tight_layout(rect=(0, 0.04, 1, 0.97), h_pad=0.3, w_pad=0.3); fig.savefig("results/06_simulacao_camera.png", dpi=130, facecolor="white")
print("figura salva")
