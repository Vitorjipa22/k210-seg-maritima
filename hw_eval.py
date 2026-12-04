"""Roda N imagens de validação na K210 de verdade (JPEG -> /flash/t.jpg -> KPU). Salva results/logits_k210.npz.
Uso: python hw_eval.py N     (kmodel já gravado em 0x300000; remove /flash/t.jpg no fim)"""
import k210util
from cfg import W, H, OW, OH, NPZ
import sys, io, time, base64, re, numpy as np, serial
from PIL import Image
N = int(sys.argv[1]) if len(sys.argv) > 1 else 12
d = np.load(NPZ); idx = np.linspace(0, len(d["xva"]) - 1, N).astype(int)
s = k210util.open_serial(timeout=1)
def paste(code, until, timeout=60):
    s.write(b"\x03"); time.sleep(.2); s.reset_input_buffer(); s.write(b"\x05"); time.sleep(.2)
    for l in code.splitlines(): s.write(l.encode() + b"\r\n"); time.sleep(0.02)
    s.write(b"\x04"); buf = b""; end = time.time() + timeout
    while time.time() < end and until.encode() not in buf and b"Error" not in buf: buf += s.read(4096)
    return buf.decode(errors="replace")
s.write(b"\x04"); time.sleep(4)   # soft reset: heap limpo
paste("import KPU as kpu, image, gc, ubinascii\ntask = kpu.load(0x300000)\nkpu.set_outputs(task, 0, %d, %d, 3)" % (OW, OH) + "\nprint('READY')", "READY\r\n>>>")
RUN = ("img = image.Image('/flash/t.jpg')\nimg.pix_to_ai()\nf = kpu.forward(task, img)\nv = f[:]\ndel img\ngc.collect()\n"
       "print('OUT', ','.join('%.4f' % x for x in v))\nprint('END')")
out, jpgs = [], []
for n, i in enumerate(idx):
    b = io.BytesIO(); Image.fromarray(d["xva"][i]).save(b, "JPEG", quality=95); raw = b.getvalue(); jpgs.append(raw)
    b64 = base64.b64encode(raw).decode()
    code = "f = open('/flash/t.jpg', 'wb')\n" + "".join("f.write(ubinascii.a2b_base64('%s'))\n" % b64[k:k + 480] for k in range(0, len(b64), 480)) + "f.close()\nprint('UP')"
    paste(code, "UP\r\n>>>")
    t0 = time.time(); r = paste(RUN, "END\r\n>>>")
    m = re.search(r"^OUT (.*)$", r, re.M)
    if not m or len(m.group(1).split(",")) != 3 * OW * OH: print("falha na imagem", i, r[-300:]); continue
    out.append(np.array([float(x) for x in m.group(1).split(",")]).reshape(3, OH, OW).transpose(1, 2, 0)); print(f"img {n+1}/{N} (val #{i}) ok", flush=True)
paste("import os\nos.remove('/flash/t.jpg')\nprint('RM')", "RM\r\n>>>")
np.savez_compressed("results/logits_k210.npz", idx=idx[:len(out)], logits=np.array(out))
