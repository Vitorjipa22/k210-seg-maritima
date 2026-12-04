"""Baixa o compilador ncc (nncase v0.2.0-beta4, o último com suporte à K210) para tools/ncc-0.2.0-beta4/.
Confere o SHA256 do arquivo baixado antes de extrair. Uso: python tools/get_tools.py"""
import hashlib, io, os, platform, stat, sys, tarfile, urllib.request, zipfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import k210util

VER = "0.2.0-beta4"
BASE = "https://github.com/kendryte/nncase/releases/download/v%s/" % VER
ASSETS = {  # (arquivo, sha256, nome do executável dentro do arquivo)
    "Windows": ("ncc_win_x86_64.zip", "a38d044052f33d71eee3ce70ef1022eb0aea2b4ffef62ad251e0dea74cf4f5cd", "ncc.exe"),
    "Linux": ("ncc_linux_x86_64.tar.xz", "b20768e444540aafd1896e72b88be7bad15302b371bf35f6039f08f6011599ae", "ncc"),
}
sysname = platform.system()
if sysname not in ASSETS:
    raise SystemExit("Sem build do ncc 0.2.0-beta4 para %s neste script (só Windows e Linux x86_64)." % sysname)
name, sha, exe = ASSETS[sysname]
dst = os.path.join("tools", "ncc-" + VER)
if os.path.isfile(os.path.join(dst, exe)):
    raise SystemExit("já existe: " + os.path.join(dst, exe))
print("baixando", BASE + name)
data = urllib.request.urlopen(BASE + name, timeout=120).read()
got = hashlib.sha256(data).hexdigest()
if got != sha:
    raise SystemExit("SHA256 diferente do esperado (%s). Arquivo descartado." % got)
os.makedirs(dst, exist_ok=True)
if name.endswith(".zip"):
    blob = zipfile.ZipFile(io.BytesIO(data)).read(exe)
else:
    blob = tarfile.open(fileobj=io.BytesIO(data), mode="r:xz").extractfile(exe).read()
path = os.path.join(dst, exe)
open(path, "wb").write(blob)
os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR)
print("ok:", path, len(blob), "bytes")
