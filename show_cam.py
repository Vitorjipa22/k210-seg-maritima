"""results/05_camera_<nome>.png: foto da K210 | segmentação na K210 | TFLite float na mesma foto. Uso: python show_cam.py nome"""
import os, sys
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
from cfg import W, H
import numpy as np, tensorflow as tf, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from PIL import Image
name = sys.argv[1]
x = np.asarray(Image.open(f"results/cam/{name}.jpg").convert("RGB")); lk = np.load(f"results/cam/{name}_logits_k210.npy")
it = tf.lite.Interpreter(model_path="model/trained.tflite", num_threads=1); it.allocate_tensors()
it.set_tensor(it.get_input_details()[0]["index"], (x.astype(np.float32) / 127.5 - 1)[None]); it.invoke()
lf = it.get_tensor(it.get_output_details()[0]["index"])
up = lambda l: tf.image.resize(l[None] if l.ndim == 3 else l, (H, W), "bilinear").numpy().argmax(-1)[0]
pk, pf = up(lk), up(lf)
CL = {0: "#f47230", 1: "#257de0", 2: "#00b894"}
def over(m):
    c = np.zeros(x.shape, np.float32)
    for k, h in CL.items(): c[m == k] = [int(h[i:i + 2], 16) for i in (1, 3, 5)]
    return (0.45 * x + 0.55 * c).astype(np.uint8)
frac = {n: float((pk == k).mean()) for k, n in enumerate(["obstáculo", "água", "céu"])}
fig, ax = plt.subplots(1, 3, figsize=(12, 3.9), facecolor="white")
for a, im, t in zip(ax, [x, over(pk), over(pf)], ["foto (câmera da K210)", "segmentação na K210 (kmodel uint8)", "segmentação TFLite float (PC)"]):
    a.imshow(im); a.axis("off"); a.set_title(t, fontsize=10.5, fontweight="bold", color="#191919")
fig.legend(handles=[Patch(color=CL[0], label="obstáculo"), Patch(color=CL[1], label="água"), Patch(color=CL[2], label="céu")], loc="lower center", ncol=3, frameon=False, fontsize=10)
fig.suptitle(f"K210 vs. float: {100*(pk == pf).mean():.1f}% dos pixels iguais · área prevista na K210: " + ", ".join(f"{n} {100*v:.0f}%" for n, v in frac.items()), x=0.01, ha="left", fontsize=9.5, color="#666666")
fig.tight_layout(rect=(0, 0.05, 1, 0.95)); fig.savefig(f"results/05_camera_{name}.png", dpi=140, facecolor="white")
print("pixels iguais K210/float: %.4f" % (pk == pf).mean(), frac, "| brilho médio da foto: %.1f" % x.mean())
