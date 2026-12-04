"""best.weights.h5 -> model/trained.tflite (float32) + data/calib_mastr/ (200 imagens reais do treino, no tamanho de cfg.py: 224x160)."""
import os, sys
os.environ.update(MODEL_ALPHA="0.5", TF_CPP_MIN_LOG_LEVEL="3")
from cfg import W as _W, H as _H, NPZ
os.environ.update(MODEL_W=str(_W), MODEL_H=str(_H))
import numpy as np, tensorflow as tf
from PIL import Image
sys.path.insert(0, "model"); import build_model as bm
m = bm.build(None); m.load_weights("model/best.weights.h5"); bm.export_tflite(m, "model/trained.tflite")
d = np.load(NPZ); idx = np.random.default_rng(0).choice(len(d["xtr"]), 200, replace=False)
os.makedirs("data/calib_mastr", exist_ok=True)
for k, i in enumerate(sorted(idx)): Image.fromarray(d["xtr"][i]).save(f"data/calib_mastr/{k:03d}.png")
print("ok", os.path.getsize("model/trained.tflite"), "bytes")
