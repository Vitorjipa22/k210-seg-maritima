"""Grava o modelo (.kfpkg) na flash da K210 em 0x300000 usando o kflash (funciona igual no Windows e no Linux).

Uso:  python board/flash_model.py                       (grava model/trained.kfpkg)
      python board/flash_model.py outro.kfpkg --yes     (sem pedir confirmação)
Porta: variável K210_PORT (ex.: COM5) ou detecção automática.

SEGURANÇA: só aceita arquivos .kfpkg. NUNCA use "kflash -A <arquivo.kmodel>": no kflash instalado, -A é o endereço de
APAGAMENTO e não o de gravação; isso apagou o firmware MaixPy (0x0) uma vez. O .kfpkg já traz o endereço certo.
"""
import os, shutil, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import k210util

args = [a for a in sys.argv[1:] if not a.startswith("--")]
pkg = args[0] if args else "model/trained.kfpkg"
if not pkg.lower().endswith(".kfpkg") or not os.path.isfile(pkg):
    raise SystemExit("informe um arquivo .kfpkg existente (recebi: %s)" % pkg)
exe = os.path.join(os.path.dirname(sys.executable), "kflash.exe" if os.name == "nt" else "kflash")
exe = exe if os.path.isfile(exe) else shutil.which("kflash")
if not exe:
    raise SystemExit("kflash não encontrado. Instale as dependências: pip install -r requirements.txt")
port = k210util.find_port()
cmd = [exe, "-p", port, "-b", "1500000", "-B", "dan", pkg]
print("Vai gravar %s na flash da K210 (%s) em 0x300000:\n  %s" % (pkg, port, " ".join(cmd)))
if "--yes" not in sys.argv:
    try:
        ok = input("Continuar? [s/N] ").strip().lower() in ("s", "sim", "y", "yes")
    except EOFError:                       # sem terminal interativo: não grava, a menos que use --yes
        ok = False
    if not ok:
        raise SystemExit("cancelado (nada foi gravado)")
raise SystemExit(subprocess.call(cmd))
