"""Roda um .kmodel no SIMULADOR do ncc (ncc infer) sobre uma pasta de imagens; grava um .bin float32 (NCHW) por imagem.
Os tempos que o ncc imprime NÃO são tempos da placa. Uso:
  python convert/infer_kmodel.py model/trained.kmodel results/ncc_out --dataset data/val_png
Windows: ncc.exe direto. Linux: Docker isolado (sem rede); --native roda o binário direto."""
import argparse, os, platform, shutil, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import k210util

VER = "0.2.0-beta4"
WIN = platform.system() == "Windows"
# O ncc é um binário Linux x86_64: em CPU ARM (Mac M1/M2, Linux ARM) o Docker precisa emulá-lo (não testado)
PLAT = ["--platform", "linux/amd64"] if platform.machine().lower() in ("arm64", "aarch64") else []
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("kmodel"); ap.add_argument("outdir")
ap.add_argument("--dataset", default="data/val_png", help="imagens (PNG/JPG) no tamanho da entrada, em ordem alfabética")
ap.add_argument("--native", action="store_true")
a = ap.parse_args()
ncc_dir = os.path.join("tools", "ncc-" + VER); ncc = os.path.join(ncc_dir, "ncc.exe" if WIN else "ncc")
if not os.path.isfile(ncc): raise SystemExit("ncc não encontrado em %s. Rode antes: python tools/get_tools.py" % ncc)
for p in (a.kmodel, a.dataset):
    if not os.path.exists(p): raise SystemExit("não encontrei: " + p)
os.makedirs(a.outdir, exist_ok=True)
args = ["infer", a.kmodel, a.outdir, "--dataset", a.dataset, "--input-mean", "0.5", "--input-std", "0.5"]
if WIN or a.native:
    cmd = [os.path.abspath(ncc)] + args
else:
    if not shutil.which("docker"): raise SystemExit("Docker não encontrado. Instale o Docker ou use --native.")
    cmd = ["docker", "run", "--rm", *PLAT, "--network", "none", "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--memory", "4g",
           "-u", "%d:%d" % (os.getuid(), os.getgid()), "-v", os.path.abspath(ncc_dir) + ":/opt/ncc:ro", "-v", os.getcwd() + ":/work",
           "-w", "/work", "ubuntu:24.04", "/opt/ncc/ncc"] + args
print(" ".join(cmd), flush=True)
r = subprocess.run(cmd)
if r.returncode: raise SystemExit("ncc infer falhou (código %d)" % r.returncode)
print("saídas em", a.outdir, "(%d arquivos)" % len([f for f in os.listdir(a.outdir) if f.endswith(".bin")]))
