"""Estágio kmodel uint8 (simulado pelo ncc infer) nas 132 imagens; junta tudo em results/metrics.json."""
import k210util  # noqa: F401
import json, numpy as np
from eval_common import *
d = np.load(NPZ); Y = d["yva"]
lq = np.stack([np.fromfile(f"results/ncc_out/{i:03d}.bin", np.float32).reshape(3, OH, OW).transpose(1, 2, 0) for i in range(len(Y))])
np.savez_compressed("results/logits_kmodel.npz", logits=lq)
res = json.load(open("results/metrics_float.json", encoding="utf-8")); res["kmodel uint8 (simulado)"] = metrics(confusion(up_argmax(lq), Y))
f = np.load("results/logits_float.npz")["tflite"]
res["_concordancia_kmodel_vs_float_pixel"] = float((up_argmax(lq) == up_argmax(f)).mean())
json.dump(res, open("results/metrics.json", "w", encoding="utf-8"), indent=1)
for k, v in res.items(): print(k, {a: round(b, 4) for a, b in v.items()} if isinstance(v, dict) else round(v, 4))
