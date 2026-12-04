"""Instala board/oled.py e board/main.py em /flash (main.py = programa de boot) e confere cada arquivo lendo de volta.
O main.py original de fábrica está em board/main_original_backup.py (restaurar = gravar esse arquivo em /flash/main.py)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import k210util  # noqa: E402  (raiz do repo, UTF-8, porta serial)
import time, base64, re, serial
FILES = [("board/oled.py", "/flash/oled.py"), ("board/main.py", "/flash/main.py")]
s = k210util.open_serial(timeout=1)
def paste(code, until, timeout=60):
    s.write(b"\x03"); time.sleep(.2); s.reset_input_buffer(); s.write(b"\x05"); time.sleep(.2)
    for l in code.splitlines(): s.write(l.encode() + b"\r\n"); time.sleep(0.02)
    s.write(b"\x04"); buf = b""; end = time.time() + timeout
    while time.time() < end and until.encode() not in buf and b"Error" not in buf: buf += s.read(4096)
    return buf.decode(errors="replace")
s.dtr = False; s.rts = True; time.sleep(.3); s.rts = False; time.sleep(1.2)   # reset; interrompe o main atual no início do boot
for _ in range(8): s.write(b"\x03"); time.sleep(.15)
time.sleep(1); s.reset_input_buffer()
paste("import ubinascii, gc\ngc.collect()\nprint('PRONTO')", "PRONTO\r\n>>>")
ok = True
for local, remote in FILES:
    raw = open(local, "rb").read(); b64 = base64.b64encode(raw).decode()
    paste("gc.collect()\nf = open('%s', 'wb')\nprint('OPEN')" % remote, "OPEN\r\n>>>")
    for k in range(0, len(b64), 2400):
        paste("".join("f.write(ubinascii.a2b_base64('%s'))\n" % b64[j:j + 480] for j in range(k, min(k + 2400, len(b64)), 480)) + "gc.collect()\nprint('W')", "W\r\n>>>")
    paste("f.close()\ngc.collect()\nprint('CLOSED')", "CLOSED\r\n>>>")
    # leitura de volta em pedaços
    got = b""
    n = int(re.search(r"LEN (\d+)", paste("f = open('%s', 'rb')\nd = f.read()\nf.close()\nprint('LEN', len(d))" % remote, "LEN ", 20) + s.read(200).decode(errors="replace")).group(1))
    for k in range(0, n, 300):
        r = paste("print('R', ubinascii.b2a_base64(d[%d:%d]).decode().strip())" % (k, k + 300), "\r\n>>>", 20)
        got += base64.b64decode(re.search(r"^R (\S+)", r, re.M).group(1))
    good = got == raw; ok &= good
    print(f"{remote}: gravado {len(got)} bytes, esperado {len(raw)} -> {'CONFERE' if good else 'DIFERENTE'}")
print("INSTALAÇÃO OK" if ok else "FALHA NA CONFERÊNCIA")
