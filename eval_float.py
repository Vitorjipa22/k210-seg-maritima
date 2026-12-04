"""Estágios float (Keras e TFLite) no conjunto de validação inteiro; salva logits em results/logits_float.npz."""
import os, sys, json
os.environ.update(MODEL_ALPHA="0.5", TF_CPP_MIN_LOG_LEVEL="3")
from cfg import W as _W, H as _H
os.environ.update(MODEL_W=str(_W), MODEL_H=str(_H))
import numpy as np, tensorflow as tf
sys.path.insert(0, "model"); import build_model as bm
from eval_common import *
d = np.load(NPZ); X, Y = d["xva"], d["yva"]; Xn = X.astype(np.float32) / 127.5 - 1.0
m = bm.build(None); m.load_weights("model/best.weights.h5")
lk = np.concatenate([m.predict_on_batch(Xn[i:i + 16]) for i in range(0, len(Xn), 16)])
it = tf.lite.Interpreter(model_path="model/trained.tflite", num_threads=1); it.allocate_tensors()
i0, o0 = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]
lt = []
for x in Xn: it.set_tensor(i0, x[None]); it.invoke(); lt.append(it.get_tensor(o0)[0])
lt = np.array(lt)
np.savez_compressed("results/logits_float.npz", keras=lk, tflite=lt)
res = {"Keras float32": metrics(confusion(up_argmax(lk), Y)), "TFLite float32": metrics(confusion(up_argmax(lt), Y))}
json.dump(res, open("results/metrics_float.json", "w", encoding="utf-8"), indent=1); print(json.dumps(res, indent=1))
