"""Teste de bancada do OLED: carrega board/oled.py por REPL, desenha moldura + texto + padrão e mede o tempo de show()."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import k210util  # noqa: E402  (raiz do repo, UTF-8, porta serial)
import serial, time
s = k210util.open_serial(timeout=1)
for _ in range(4): s.write(b"\x03"); time.sleep(.3)
time.sleep(.5); s.reset_input_buffer()
def paste(code, until, timeout=60):
    s.write(b"\x03"); time.sleep(.2); s.reset_input_buffer(); s.write(b"\x05"); time.sleep(.2)
    for l in code.splitlines(): s.write(l.encode() + b"\r\n"); time.sleep(0.02)
    s.write(b"\x04"); buf = b""; end = time.time() + timeout
    while time.time() < end and b"\nFIM" not in buf and b"Error" not in buf: buf += s.read(4096)
    return buf.decode(errors="replace")
src = open("board/oled.py", encoding="utf-8").read()
r = paste(src + """
import time
o = OLED()
o.clear()
o.rect(0, 0, 128, 64, fill=0)
o.text(8, 8, 'OLED OK', 4)
o.text(8, 36, 'K210 FPS 1.9', 2)
for i in range(14):
    for j in range(10):
        c = (i + j) % 3
        x, y = 8 + i * 4, 52 + 0
o.rect(4, 56, 120, 4, fill=1)
t = time.ticks_ms(); o.show(); dt = time.ticks_diff(time.ticks_ms(), t)
print('SHOW_MS', dt)
print('FIM')""", "\nFIM")
print("\n".join(l for l in r.splitlines() if l.startswith("SHOW") or "rror" in l) or r[-500:])
