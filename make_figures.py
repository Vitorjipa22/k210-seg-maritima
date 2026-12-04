import k210util  # noqa: F401
import json, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from eval_common import *
d = np.load(NPZ); X, Y = d["xva"], d["yva"]
LF = np.load("results/logits_float.npz"); lk, lt = LF["keras"], LF["tflite"]; lq = np.load("results/logits_kmodel.npz")["logits"]
K = np.load("results/logits_k210.npz"); kidx, lh = K["idx"], K["logits"]
P = {"Keras float32": up_argmax(lk), "kmodel uint8 (sim.)": up_argmax(lq)}
PH = up_argmax(lh)
SURF, INK, MUTED, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
CL = {0: "#f47230", 1: "#257de0", 2: "#00b894"}; IGN = "#9c9c9c"      # obstáculo, água, céu (slots 2,1,3 da paleta)
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
def style(a):
    a.set_facecolor(SURF); a.grid(axis="x", color=GRID, lw=1); a.set_axisbelow(True); a.tick_params(length=0)
    for s in ("top", "right", "left"): a.spines[s].set_visible(False)

# ---------- Fig 2: degradação ----------
M = json.load(open("results/metrics.json", encoding="utf-8")); names = ["mIoU", "IoU_obstaculo", "IoU_agua", "IoU_ceu"]; lab = ["mIoU", "IoU obstáculo", "IoU água", "IoU céu"]
st = [("Keras float32", "#257de0", "o"), ("TFLite float32", "#f47230", "s"), ("kmodel uint8 (simulado)", "#00b894", "D")]
sub = np.zeros((3, 3), np.int64)
def sub_iou(pred): return metrics(confusion(pred, Y[kidx]))["mIoU"]
sub_f, sub_q, sub_h = sub_iou(up_argmax(lk[kidx])), sub_iou(up_argmax(lq[kidx])), sub_iou(PH)
fig, ax = plt.subplots(1, 3, figsize=(15, 4.8), facecolor=SURF, gridspec_kw={"width_ratios": [1.1, 1.1, 0.8]})
for a in ax: style(a)
y = np.arange(4)[::-1]
for k, (n, c, mk) in enumerate(st):
    v = [M[n][m] for m in names]; ax[0].plot(v, y + (1 - k) * 0.17, mk, ms=9, color=c, mec=SURF, mew=1.5, ls="none", label=n)
ax[0].set_yticks(y, [f"{l}\n{M['Keras float32'][m]:.4f}" for l, m in zip(lab, names)], color=INK); ax[0].set_xlim(0.86, 1.005); ax[0].set_title("Métricas por estágio\n(132 imagens de validação)", loc="left", color=INK, fontsize=11.5, fontweight="bold")
ax[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.09), ncol=3, fontsize=8.5, labelcolor=INK, handletextpad=0.2, columnspacing=1.0)
base = M["Keras float32"]
for k, (n, c, mk) in enumerate(st[1:]):
    dv = [(M[n][m] - base[m]) * 100 for m in names]; ax[1].plot(dv, y + (0.5 - k) * 0.2, mk, ms=9, color=c, mec=SURF, mew=1.5, ls="none")
    for i, v in enumerate(dv): ax[1].text(v + 0.012, y[i] + (0.5 - k) * 0.2, f"{v:+.3f}", ha="left", va="center", color=INK, fontsize=8.5)
ax[1].axvline(0, color=MUTED, lw=1.2); ax[1].set_yticks(y, lab, color=INK); ax[1].set_xlim(-0.30, 0.10); ax[1].set_ylim(-0.6, 3.5)
ax[1].set_title("Variação vs. Keras float\n(pontos percentuais)", loc="left", color=INK, fontsize=11.5, fontweight="bold")
vals = [("float32 (Keras)", sub_f, "#257de0", "o"), ("kmodel uint8 (sim.)", sub_q, "#00b894", "D"), ("K210 (hardware)", sub_h, "#f2a600", "^")]
for i, (n, v, c, mk) in enumerate(vals):
    ax[2].plot(v, 2 - i, mk, ms=10, color=c, mec=SURF, mew=1.5); ax[2].text(v, 2 - i + 0.28, f"{v:.4f}", ha="center", color=INK, fontsize=9.5)
ax[2].set_yticks([2, 1, 0], [n for n, *_ in vals], color=INK); ax[2].set_ylim(-0.6, 2.7)
ax[2].set_xlim(min(sub_f, sub_q, sub_h) - 0.01, max(sub_f, sub_q, sub_h) + 0.01)
ax[2].set_title(f"mIoU em {len(kidx)} imagens\n(na placa)", loc="left", color=INK, fontsize=11.5, fontweight="bold")
conc = float((PH == up_argmax(lq[kidx])).mean())
ax[2].text(0.0, -0.22, f"K210 vs. simulador:\n{conc*100:.2f}% dos pixels iguais", transform=ax[2].transAxes, color=MUTED, fontsize=9)
fig.suptitle(f"Degradação por conversão: Keras → TFLite → kmodel uint8 → K210   (α=0.5, {W}×{H})", x=0.01, ha="left", color=MUTED, fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig("results/02_degradacao.png", dpi=150, facecolor=SURF)
print("subset mIoU float/sim/k210", round(sub_f, 4), round(sub_q, 4), round(sub_h, 4), "concordância K210/sim", round(conc, 4))

# ---------- Fig 3/4: imagens ----------
def over(x, m):
    o = x.astype(np.float32).copy(); col = np.zeros_like(o)
    for c, h in CL.items(): col[m == c] = np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)])
    col[m == 255] = np.array([int(IGN[i:i + 2], 16) for i in (1, 3, 5)])
    return (0.45 * o + 0.55 * col).astype(np.uint8)
def grid(rows, cols, fname, title, ids):
    fig, ax = plt.subplots(len(ids), len(cols), figsize=(2.9 * len(cols), 2.25 * len(ids)), facecolor=SURF)
    for r, i in enumerate(ids):
        for c, (n, fn) in enumerate(cols):
            a = ax[r, c]; a.axis("off"); img = fn(i)
            a.imshow(img if img is not None else np.full((H, W, 3), 245, np.uint8))
            if img is None: a.text(W / 2, H / 2, "não rodada na placa", ha="center", va="center", color=MUTED, fontsize=8)
            if r == 0: a.set_title(n, color=INK, fontsize=10.5, fontweight="bold")
    fig.legend(handles=[Patch(color=CL[0], label="obstáculo"), Patch(color=CL[1], label="água"), Patch(color=CL[2], label="céu"), Patch(color=IGN, label="ignorar")],
               loc="lower center", ncol=4, frameon=False, fontsize=10, labelcolor=INK)
    fig.suptitle(title, x=0.01, y=0.995, ha="left", color=MUTED, fontsize=10); fig.tight_layout(rect=(0, 0.04, 1, 0.97), h_pad=0.4, w_pad=0.3)
    fig.savefig(fname, dpi=130, facecolor=SURF); plt.close(fig)
hw = {int(i): PH[k] for k, i in enumerate(kidx)}
cols = [("imagem", lambda i: X[i]), ("máscara real", lambda i: over(X[i], Y[i])), ("Keras float32", lambda i: over(X[i], P["Keras float32"][i])),
        ("kmodel uint8 (sim.)", lambda i: over(X[i], P["kmodel uint8 (sim.)"][i])), ("K210 (hardware)", lambda i: over(X[i], hw[i]) if i in hw else None)]
sel = [int(kidx[k]) for k in (0, 2, 4, 6, 8, 11)]
grid(None, cols, "results/03_exemplos.png", "Validação (MaSTr1325): imagem, máscara real e predições em cada estágio", sel)
per = np.array([metrics(confusion(P["Keras float32"][i:i + 1], Y[i:i + 1]))["mIoU"] for i in range(len(Y))])
worst = [int(i) for i in np.argsort(per)[:6]]
grid(None, cols[:4], "results/04_piores_casos.png", "6 piores imagens de validação (por mIoU da imagem, Keras float): mIoU " + ", ".join(f"{per[i]:.2f}" for i in worst), worst)
print("piores:", worst, np.round(per[worst], 3))
