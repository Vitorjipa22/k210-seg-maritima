"""Compara o treino com ImageNet (train.log) e o controle sem pré-treino (train_scratch.log).
Gera results/07_controle_sem_imagenet.png e results/metrics_controle.json."""
import json, re
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import k210util  # noqa: F401  (raiz do repo, UTF-8)

RE = re.compile(r"ep (\d+)/(\d+) loss ([\d.]+) vloss ([\d.]+) val mIoU ([\d.]+) IoU\[obst,agua,ceu\] \[\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*\] acc ([\d.]+) t (\d+)s")


def load(path):
    rows = [RE.match(l) for l in open(path, encoding="utf-8", errors="ignore")]
    r = np.array([[float(g) for g in m.groups()] for m in rows if m])
    return dict(ep=r[:, 0], loss=r[:, 2], vloss=r[:, 3], miou=r[:, 4], iou=r[:, 5:8], acc=r[:, 8], t=r[:, 9])


RUNS = [("Com ImageNet (modelo final)", "train.log", "#257de0"), ("Do zero (controle)", "train_scratch.log", "#f47230")]
D = {name: load(p) for name, p, _ in RUNS}


def first(r, th):
    i = np.nonzero(r["miou"] >= th)[0]
    return int(r["ep"][i[0]]) if len(i) else None


out = {}
for name, d in D.items():
    b = int(np.argmax(d["miou"]))
    out[name] = {
        "epocas": int(d["ep"][-1]), "melhor_epoca": int(d["ep"][b]), "melhor_mIoU": float(d["miou"][b]),
        "IoU_obstaculo_agua_ceu_no_melhor": [float(x) for x in d["iou"][b]], "acc_pixel_no_melhor": float(d["acc"][b]),
        "epoca1": {"loss_treino": float(d["loss"][0]), "loss_val": float(d["vloss"][0]), "mIoU": float(d["miou"][0])},
        "epoca_final": {"loss_treino": float(d["loss"][-1]), "loss_val": float(d["vloss"][-1]), "mIoU": float(d["miou"][-1])},
        "primeira_epoca_mIoU_ge_0.90": first(d, 0.90), "primeira_epoca_mIoU_ge_0.95": first(d, 0.95),
        "tempo_total_s": float(d["t"][-1]),
    }
json.dump(out, open("results/metrics_controle.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)

SURF, INK, MUTED, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.8), facecolor=SURF)
PANELS = [("vloss", "Perda de validação (escala log)", "perda (CE ponderada)"), ("miou", "mIoU de validação", "mIoU (132 imagens)"),
          ("obst", "IoU do obstáculo na validação", "IoU obstáculo")]
for a, (key, title, yl) in zip(ax, PANELS):
    a.set_facecolor(SURF); a.grid(axis="y", color=GRID, lw=1); a.set_axisbelow(True)
    for s in ("top", "right", "left"): a.spines[s].set_visible(False)
    a.tick_params(length=0); a.set_xlabel("época"); a.set_ylabel(yl); a.set_xlim(1, 40)
    a.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold")
    for name, _, color in RUNS:
        d = D[name]; y = d["vloss"] if key == "vloss" else d["miou"] if key == "miou" else d["iou"][:, 0]
        a.plot(d["ep"], y, color=color, lw=2, label=name)
        if key != "vloss":
            b = int(np.argmax(y)); a.plot(d["ep"][b], y[b], "o", ms=9, color=color, mec=SURF, mew=2)
            a.annotate(f"{y[b]:.3f}", (d["ep"][b], y[b]), xytext=(0, 9 if color == RUNS[0][2] else -19), textcoords="offset points", ha="center", color=INK, fontsize=10)
        else:
            a.annotate(f"{y[-1]:.3f}", (d["ep"][-1], y[-1]), xytext=(-2, 8), textcoords="offset points", ha="right", color=INK, fontsize=10)
    if key == "vloss": a.set_yscale("log")
    if key == "miou": a.set_ylim(0, 1.0)
    if key == "obst": a.set_ylim(0, 1.0)
ax[0].legend(frameon=False, loc="upper right", fontsize=10, labelcolor=INK)
ax[1].annotate("do zero: prevê só \"céu\"\nnas épocas 1–5", (3, D["Do zero (controle)"]["miou"][2]), xytext=(9, 0.42), color=INK, fontsize=10,
               arrowprops=dict(arrowstyle="-", color=MUTED, lw=1))
from cfg import W, H
fig.suptitle(f"Controle sem pré-treino · MobileNetV1 α=0.5 · {W}×{H} · mesmos dados, hiperparâmetros e 40 épocas · uma execução (uma semente) de cada", x=0.01, ha="left", color=MUTED, fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig("results/07_controle_sem_imagenet.png", dpi=150, facecolor=SURF)
for name, o in out.items(): print(name, "melhor", o["melhor_epoca"], round(o["melhor_mIoU"], 4), "| ep1 mIoU", round(o["epoca1"]["mIoU"], 4))
