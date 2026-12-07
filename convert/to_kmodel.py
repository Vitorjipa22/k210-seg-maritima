"""TFLite float32 -> kmodel V4 (quantização pós-treino uint8) com o ncc do nncase v0.2.0-beta4, mais o .kfpkg.

Uso:  python convert/to_kmodel.py                      (padrões: model/trained.tflite, data/calib_mastr)
      python convert/to_kmodel.py --tflite X.tflite --out Y.kmodel --dataset pasta_de_imagens

  Windows: roda o ncc.exe direto (baixe antes com: python tools/get_tools.py).
  Linux:   roda o ncc dentro de um contêiner Docker isolado (sem rede, sem privilégios), como no desenvolvimento;
           use --native para rodar o binário direto, sem Docker.
O ncc imprime a "Working memory usage": precisa ficar pequena (224x160 a=0.5 = 1,29 MB) para caber junto com a câmera.
"""
import argparse, os, platform, shutil, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import k210util
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_kfpkg import make_kfpkg

VER = "0.2.0-beta4"
WIN = platform.system() == "Windows"
# O ncc é um binário Linux x86_64: em CPU ARM (Mac M1/M2, Linux ARM) o Docker precisa emulá-lo (não testado)
PLAT = ["--platform", "linux/amd64"] if platform.machine().lower() in ("arm64", "aarch64") else []

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--tflite", default="model/trained.tflite")
ap.add_argument("--out", default="model/trained.kmodel")
ap.add_argument("--dataset", default="data/calib_mastr", help="imagens de calibração (PNG/JPG), todas do tamanho da entrada")
ap.add_argument("--native", action="store_true", help="no Linux, roda o ncc sem Docker")
ap.add_argument("--no-kfpkg", action="store_true", help="não gera o .kfpkg")
a, extra = ap.parse_known_args()

ncc_dir = os.path.join("tools", "ncc-" + VER)
ncc = os.path.join(ncc_dir, "ncc.exe" if WIN else "ncc")
if not os.path.isfile(ncc):
    raise SystemExit("ncc não encontrado em %s. Rode antes: python tools/get_tools.py" % ncc)
for p in (a.tflite, a.dataset):
    if not os.path.exists(p):
        raise SystemExit("não encontrei: " + p)
args = ["compile", a.tflite, a.out, "-i", "tflite", "-o", "kmodel", "-t", "k210", "--dataset", a.dataset,
        "--input-mean", "0.5", "--input-std", "0.5", "--inference-type", "uint8", "-v"] + extra

if WIN or a.native:
    cmd = [os.path.abspath(ncc)] + args
else:
    if not shutil.which("docker"):
        raise SystemExit("Docker não encontrado. Instale o Docker ou use --native para rodar o ncc direto.")
    cmd = ["docker", "run", "--rm", *PLAT, "--network", "none", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
           "--memory", "4g", "-u", "%d:%d" % (os.getuid(), os.getgid()),
           "-v", os.path.abspath(ncc_dir) + ":/opt/ncc:ro", "-v", os.getcwd() + ":/work", "-w", "/work",
           "ubuntu:24.04", "/opt/ncc/ncc"] + args
print(" ".join(cmd), flush=True)
r = subprocess.run(cmd)
if r.returncode:
    raise SystemExit("ncc falhou (código %d)" % r.returncode)
print("kmodel: %s (%d bytes)" % (a.out, os.path.getsize(a.out)))
if not a.no_kfpkg:
    out = os.path.splitext(a.out)[0] + ".kfpkg"
    make_kfpkg(a.out, out)
    print("kfpkg:  %s (%d bytes)" % (out, os.path.getsize(out)))
