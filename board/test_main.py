"""Carrega board/main.py (sem o laço final) na K210 por REPL, roda 30 passos e baixa um quadro com sobreposição."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import k210util  # noqa: E402  (raiz do repo, UTF-8, porta serial)
import sys, time, re, base64, serial
s = k210util.open_serial(timeout=1)
def reset(): s.dtr = False; s.rts = True; time.sleep(.3); s.rts = False; time.sleep(6); s.reset_input_buffer()
def paste(code, until, timeout=180):
    s.write(b"\x03"); time.sleep(.2); s.reset_input_buffer(); s.write(b"\x05"); time.sleep(.2)
    for l in code.splitlines(): s.write(l.encode() + b"\r\n"); time.sleep(0.02)
    s.write(b"\x04"); buf = b""; end = time.time() + timeout
    while time.time() < end and until.encode() not in buf and b"Error" not in buf and b"Out of memory" not in buf: buf += s.read(4096)
    return buf.decode(errors="replace")
src = open("board/main.py", encoding="utf-8").read().split("# ---- loop ----")[0]
name = sys.argv[1] if len(sys.argv) > 1 else "main"
reset()
r = paste(src + """
t0 = time.ticks_ms(); fl = []
for i in range(30):
    show, cls, fps = step(); fl.append(fps); gc.collect()
dt = time.ticks_diff(time.ticks_ms(), t0)
print('WALL_FPS', 30000.0 / dt, 'MIN', min(fl), 'MAX', max(fl), 'MEM', gc.mem_free(), 'LCD', HAS_LCD)
print(ascii_map(cls))
raw = show.to_bytes()
print('SAVED', len(raw))""", "SAVED 153600\r\n")
print("\n".join(l for l in r.splitlines() if l.startswith(("WALL", "O", "~", "^", "erro", "Trace", "MemoryError")) or "Error" in l or "memory" in l))
if "SAVED 153600" not in r.split("print('SAVED', len(raw))")[-1]: print(r[-400:]); sys.exit(1)
r = paste("import ubinascii\nprint('LEN', len(raw))\nfor i in range(0, len(raw), 300): print('B', ubinascii.b2a_base64(raw[i:i+300]).decode().strip())\nprint('FIM')", "FIM\r\n>>>", timeout=240)
raw = base64.b64decode("".join(re.findall(r"^B (\S+)", r, re.M))); assert len(raw) == 153600, len(raw)
import numpy as np
from PIL import Image
a = np.frombuffer(raw, ">u2").reshape(240, 320).astype(np.uint16)   # RGB565 big-endian
rgb = np.stack([(a >> 11) << 3, ((a >> 5) & 63) << 2, (a & 31) << 3], -1).astype(np.uint8)
Image.fromarray(rgb).save(f"results/cam/{name}_overlay.png"); jpg = raw
print("quadro salvo")
