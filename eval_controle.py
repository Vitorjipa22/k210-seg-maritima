"""Avalia o controle (pesos iniciados do zero) em todos os estágios, SÓ NO PC: Keras float -> TFLite -> kmodel uint8 (ncc infer).
Gera results/metrics_controle_conversao.json, results/logits_controle.npz e as figuras 08 (degradação, com/sem ImageNet) e 09 (exemplos).
Não grava nada na placa; o controle não foi executado na K210.
Pré-requisitos: model/scratch.weights.h5 (INIT_WEIGHTS=none python train.py 40), data/mastr_224x160.npz, data/val_png,
tools/ncc-0.2.0-beta4 (python tools/get_tools.py) e, no Linux, Docker. Uso: python eval_controle.py            (pipeline completo, ~5 min)
     python eval_controle.py --figuras  (só redesenha as figuras)"""
import os, sys, json, re, subprocess
os.environ.update(MODEL_ALPHA="0.5", TF_CPP_MIN_LOG_LEVEL="3")
from cfg import W as _W, H as _H
os.environ.update(MODEL_W=str(_W), MODEL_H=str(_H))
import numpy as np, tensorflow as tf, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
sys.path.insert(0, "model"); import build_model as bm
from eval_common import *

d = np.load(NPZ); X, Y = d["xva"], d["yva"]; Xn = X.astype(np.float32) / 127.5 - 1.0
FIG_ONLY = "--figuras" in sys.argv   # só redesenha as figuras a partir de results/logits_controle.npz e metrics_controle_conversao.json
if FIG_ONLY:
    z = np.load("results/logits_controle.npz"); lk, lt, lq = z["keras"], z["tflite"], z["kmodel"]
    res = json.load(open("results/metrics_controle_conversao.json", encoding="utf-8"))
else:
    # 1) Keras float e TFLite float do controle
    m = bm.build(None); m.load_weights("model/scratch.weights.h5")
    lk = np.concatenate([m.predict_on_batch(Xn[i:i + 16]) for i in range(0, len(Xn), 16)])
    bm.export_tflite(m, "model/scratch.tflite")
    it = tf.lite.Interpreter(model_path="model/scratch.tflite", num_threads=1); it.allocate_tensors()
    i0, o0 = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]
    lt = []
    for x in Xn: it.set_tensor(i0, x[None]); it.invoke(); lt.append(it.get_tensor(o0)[0])
    lt = np.array(lt)
    # 2) ncc: quantização uint8 (mesma calibração do modelo final) e simulação nas 132 imagens de validação
    def run(*a):
        r = subprocess.run([sys.executable, *a], capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode: raise SystemExit("falhou: %s\n%s" % (" ".join(a), (r.stdout + r.stderr)[-1500:]))
        return r.stdout
    out = run("convert/to_kmodel.py", "--tflite", "model/scratch.tflite", "--out", "model/scratch.kmodel", "--no-kfpkg")
    mem = re.findall(r"[Ww]orking memory usage[^\n]*", out); print("ncc compile:", mem[-1] if mem else "(linha de memória não encontrada)")
    run("convert/infer_kmodel.py", "model/scratch.kmodel", "results/ncc_out_scratch", "--dataset", "data/val_png")
    lq = np.stack([np.fromfile(f"results/ncc_out_scratch/{i:03d}.bin", np.float32).reshape(3, OH, OW).transpose(1, 2, 0) for i in range(len(Y))])
    np.savez_compressed("results/logits_controle.npz", keras=lk, tflite=lt, kmodel=lq)
    res = {"Keras float32": metrics(confusion(up_argmax(lk), Y)), "TFLite float32": metrics(confusion(up_argmax(lt), Y)),
           "kmodel uint8 (simulado)": metrics(confusion(up_argmax(lq), Y))}
    res["_concordancia_kmodel_vs_float_pixel"] = float((up_argmax(lq) == up_argmax(lt)).mean())
    res["_ncc_working_memory"] = mem[-1] if mem else None
    json.dump(res, open("results/metrics_controle_conversao.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    for k, v in res.items(): print(k, {a: round(b, 4) for a, b in v.items()} if isinstance(v, dict) else v if isinstance(v, str) or v is None else round(v, 4))

# 3) figuras
M0 = json.load(open("results/metrics.json", encoding="utf-8")); lq0 = np.load("results/logits_kmodel.npz")["logits"]   # modelo final (com ImageNet)
SURF, INK, MUTED, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"; CL = {0: "#f47230", 1: "#257de0", 2: "#00b894"}; IGN = "#9c9c9c"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
def style(a):
    a.set_facecolor(SURF); a.grid(axis="x", color=GRID, lw=1); a.set_axisbelow(True); a.tick_params(length=0)
    for s in ("top", "right", "left"): a.spines[s].set_visible(False)
names = ["mIoU", "IoU_obstaculo", "IoU_agua", "IoU_ceu"]; lab = ["mIoU", "IoU obstáculo", "IoU água", "IoU céu"]
MODELS = [("Com ImageNet (modelo final)", M0, BLUE), ("Do zero (controle)", res, ORANGE)]
fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.8), facecolor=SURF)
for a in ax: style(a)
y = np.arange(4)[::-1]
for k, (n, M, c) in enumerate(MODELS):
    off = 0.16 * (1 - 2 * k)
    for j, mk, stage, key in ((0, "o", "Keras float32", "Keras float32"), (1, "D", "kmodel uint8 (simulado)", "kmodel uint8 (simulado)")):
        v = [M[key][mm] for mm in names]
        ax[0].plot(v, y + off, mk, ms=9, color=c, mec=SURF, mew=1.5, ls="none")
    for i, mm in enumerate(names):
        ax[0].plot([M["Keras float32"][mm], M["kmodel uint8 (simulado)"][mm]], [y[i] + off] * 2, color=c, lw=2, alpha=.55, zorder=1)
    dv = [(M["kmodel uint8 (simulado)"][mm] - M["Keras float32"][mm]) * 100 for mm in names]
    ax[1].plot(dv, y + off, "D", ms=9, color=c, mec=SURF, mew=1.5, ls="none", label=n)
    for i, v in enumerate(dv): ax[1].text(v + (0.07 if v >= 0 else -0.07), y[i] + off, f"{v:+.3f}", ha="left" if v >= 0 else "right", va="center", color=INK, fontsize=8.5)
ax[0].set_yticks(y, lab, color=INK); ax[0].set_xlim(0.74, 1.005)
ax[0].set_title("Métricas: Keras float (●) → kmodel uint8 (◆)\n(132 imagens de validação)", loc="left", color=INK, fontsize=11.5, fontweight="bold")
ax[1].axvline(0, color=MUTED, lw=1.2); ax[1].set_yticks(y, lab, color=INK); ax[1].set_ylim(-0.6, 3.5)
lim = max(0.1, max(abs((M[n2][mm] - M["Keras float32"][mm]) * 100) for _, M, _ in MODELS for n2 in ("kmodel uint8 (simulado)",) for mm in names) * 1.6); ax[1].set_xlim(-lim, lim)
ax[1].set_title("Variação do kmodel uint8 vs. Keras float\n(pontos percentuais)", loc="left", color=INK, fontsize=11.5, fontweight="bold")
ax[1].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, fontsize=9.5, labelcolor=INK)
fig.suptitle(f"Degradação pela quantização (ncc, PTQ uint8), com e sem pré-treino ImageNet · α=0.5 · {W}×{H} · simulador do ncc, não a placa", x=0.01, ha="left", color=MUTED, fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig("results/08_degradacao_controle.png", dpi=150, facecolor=SURF)

P0, P1 = up_argmax(lq0), up_argmax(lq)
def img_miou(p, g):
    v = g != 255; ious = []
    for c in range(3):
        u = ((p == c) | (g == c)) & v
        if u.any(): ious.append(((p == c) & (g == c) & v).sum() / u.sum())
    return float(np.mean(ious))
per1 = np.array([img_miou(P1[i], Y[i]) for i in range(len(Y))]); per0 = np.array([img_miou(P0[i], Y[i]) for i in range(len(Y))])
ids = [0, 64, 107] + [int(i) for i in np.argsort(per1)[:3] if int(i) not in (0, 64, 107)][:3]
def over(x, mk):
    o = x.astype(np.float32); col = np.zeros_like(o)
    for c, h in CL.items(): col[mk == c] = [int(h[i:i + 2], 16) for i in (1, 3, 5)]
    col[mk == 255] = [int(IGN[i:i + 2], 16) for i in (1, 3, 5)]
    return (0.45 * o + 0.55 * col).astype(np.uint8)
cols = [("Imagem", lambda i: X[i]), ("Máscara real", lambda i: over(X[i], Y[i])),
        ("Com ImageNet (kmodel sim.)", lambda i: over(X[i], P0[i])), ("Do zero (kmodel sim.)", lambda i: over(X[i], P1[i]))]
fig, ax = plt.subplots(len(ids), len(cols), figsize=(2.9 * len(cols), 2.25 * len(ids) + 0.6), facecolor=SURF)
for r, i in enumerate(ids):
    for c, (n, fn) in enumerate(cols):
        a = ax[r, c]; a.axis("off"); a.imshow(fn(i))
        if r == 0: a.set_title(n, fontsize=10, fontweight="bold", color=INK)
    ax[r, 2].text(2, H - 4, f"val #{i} · mIoU {per0[i]:.2f}", color="white", fontsize=8, va="bottom", bbox=dict(fc="black", alpha=.55, pad=1.5, lw=0))
    ax[r, 3].text(2, H - 4, f"mIoU {per1[i]:.2f}" + ("  (pior do controle)" if i not in (0, 64, 107) else ""), color="white", fontsize=8, va="bottom", bbox=dict(fc="black", alpha=.55, pad=1.5, lw=0))
fig.legend(handles=[Patch(color=CL[k], label=n) for k, n in enumerate(["obstáculo", "água", "céu"])] + [Patch(color=IGN, label="ignorar")], loc="lower center", ncol=4, frameon=False, fontsize=10)
fig.suptitle("Mesmas imagens de validação: modelo final (com ImageNet) e controle (do zero) · 3 imagens fixas + as piores do controle (sem repetir)", x=0.01, ha="left", color=MUTED, fontsize=10)
fig.tight_layout(rect=(0, 0.04, 1, 0.97), h_pad=0.3, w_pad=0.3); fig.savefig("results/09_exemplos_controle.png", dpi=130, facecolor=SURF)
print("ids dos exemplos:", ids, "| mIoU médio por imagem: com ImageNet %.4f, do zero %.4f" % (per0.mean(), per1.mean()))
