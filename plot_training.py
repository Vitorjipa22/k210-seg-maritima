"""results/01_treino.png: perda de treino por época + mIoU e IoU por classe na validação (lidos de train.log)."""
import re, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
rows = [re.match(r"ep (\d+)/(\d+) loss ([\d.]+) vloss ([\d.]+) val mIoU ([\d.]+) IoU\[obst,agua,ceu\] \[\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*\] acc ([\d.]+)", l)
        for l in open("train.log", encoding="utf-8", errors="ignore")]
r = np.array([[float(g) for g in m.groups()] for m in rows if m])
ep, loss, vloss, miou, iou, acc = r[:, 0], r[:, 2], r[:, 3], r[:, 4], r[:, 5:8], r[:, 8]
SURF, INK, MUTED, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
C = {"obstáculo": "#f47230", "água": "#257de0", "céu": "#00b894", "mIoU": "#191919", "loss": "#257de0"}
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.6), facecolor=SURF)
for a in ax:
    a.set_facecolor(SURF); a.grid(axis="y", color=GRID, lw=1); a.set_axisbelow(True)
    for s in ("top", "right", "left"): a.spines[s].set_visible(False)
    a.tick_params(length=0); a.set_xlabel("época")
# painel 1: perda de treino
ax[0].plot(ep, loss, color=C["loss"], lw=2, label="treino"); ax[0].plot(ep, vloss, color="#f47230", lw=2, label="validação"); ax[0].legend(frameon=False, loc="upper right", fontsize=10, labelcolor=INK); ax[0].set_ylabel("perda (CE ponderada)")
ax[0].set_title("Perda por época (treino e validação)", loc="left", color=INK, fontsize=12, fontweight="bold")
ax[0].set_ylim(0, max(loss.max(), vloss.max()) * 1.08)
# painel 2: métricas de validação (um eixo só)
for k, name in enumerate(["obstáculo", "água", "céu"]):
    ax[1].plot(ep, iou[:, ["obstáculo", "água", "céu"].index(name)], color=C[name], lw=2, label=f"IoU {name}")
ax[1].plot(ep, miou, color=C["mIoU"], lw=2.4, label="mIoU")
b = int(np.argmax(miou)); ax[1].plot(ep[b], miou[b], "o", ms=9, color=C["mIoU"], mec=SURF, mew=2)
ax[1].annotate(f"melhor: {miou[b]:.3f} (época {int(ep[b])})", (ep[b], miou[b]), xytext=(0, -26), textcoords="offset points", ha="center", color=INK, fontsize=10)
ax[1].set_ylabel("IoU na validação (132 imagens)"); ax[1].set_ylim(max(0, iou.min() - 0.05), 1.0)
ax[1].set_title("Métricas de validação por época", loc="left", color=INK, fontsize=12, fontweight="bold")
ax[1].legend(frameon=False, loc="lower right", fontsize=10, labelcolor=INK)
for a in ax: a.set_xlim(1, max(ep[-1], 2))
from cfg import W, H
fig.suptitle(f"MobileNetV1 α=0.5 · {W}×{H} · MaSTr1325", x=0.01, ha="left", color=MUTED, fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig("results/01_treino.png", dpi=150, facecolor=SURF)
print("épocas", len(ep), "melhor mIoU", miou.max())
