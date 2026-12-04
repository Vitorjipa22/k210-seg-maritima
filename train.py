"""Treina MobileNetV1 α=0.5 224x160 (cabeça stride 16) no MaSTr1325. Uso: python train.py [epochs]"""
import os, sys, time
os.environ.update(MODEL_ALPHA="0.5", TF_CPP_MIN_LOG_LEVEL="3")
from cfg import W as _W, H as _H, NPZ
os.environ.update(MODEL_W=str(_W), MODEL_H=str(_H))
import numpy as np, tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(int(os.environ.get("TRAIN_THREADS", 6)))
tf.config.threading.set_inter_op_parallelism_threads(2)
sys.path.insert(0, "model"); import build_model as bm

EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 40
BS, LR = 16, 5e-4
CW = tf.constant([3.0, 1.0, 1.0])  # obstáculo pesa mais (8% dos pixels)
d = np.load(NPZ); xtr, ytr, xva, yva = d["xtr"], d["ytr"], d["xva"], d["yva"]

INIT = os.environ.get("INIT_WEIGHTS", "imagenet")          # "none" = controle sem pré-treino
WOUT = os.environ.get("WEIGHTS_OUT", "model/scratch.weights.h5" if INIT == "none" else "model/best.weights.h5")   # o controle sem ImageNet nunca sobrescreve o modelo final
base = bm.build(None if INIT == "none" else INIT)                                   # saída 12x16x3 (é o que vai pro K210)
train_model = tf.keras.Model(base.input, tf.keras.layers.Resizing(bm.H, bm.W, interpolation="bilinear")(base.output))

def loss_fn(y, logits):                                       # y: (B,H,W) uint8, 255 = ignorar
    y = tf.cast(y, tf.int32); valid = tf.cast(y != 255, tf.float32); y0 = tf.where(y == 255, 0, y)
    ce = tf.nn.sparse_softmax_cross_entropy_with_logits(y0, logits)
    w = tf.gather(CW, y0) * valid
    return tf.reduce_sum(ce * w) / (tf.reduce_sum(w) + 1e-6)

def augment(x, y):
    x = tf.cast(x, tf.float32); y = y[..., None]
    if tf.random.uniform(()) < 0.5: x, y = x[:, ::-1], y[:, ::-1]
    s = tf.random.uniform((), 0.7, 1.0); ch, cw = tf.cast(bm.H * s, tf.int32), tf.cast(bm.W * s, tf.int32)
    oy = tf.random.uniform((), 0, bm.H - ch + 1, tf.int32); ox = tf.random.uniform((), 0, bm.W - cw + 1, tf.int32)
    x = tf.image.resize(x[oy:oy + ch, ox:ox + cw], (bm.H, bm.W), "bilinear")
    y = tf.image.resize(y[oy:oy + ch, ox:ox + cw], (bm.H, bm.W), "nearest")[..., 0]
    x = tf.image.random_brightness(x, 30.0); x = tf.image.random_contrast(x, 0.7, 1.3)
    x = tf.image.random_saturation(x, 0.7, 1.3); x = tf.clip_by_value(x, 0, 255)
    return x / 127.5 - 1.0, tf.cast(y, tf.uint8)

ds = (tf.data.Dataset.from_tensor_slices((xtr, ytr)).shuffle(len(xtr), reshuffle_each_iteration=True)
      .map(augment, num_parallel_calls=2).batch(BS, drop_remainder=True).prefetch(1))
steps = len(xtr) // BS
lr = tf.keras.optimizers.schedules.CosineDecay(LR, EPOCHS * steps, alpha=0.02)
train_model.compile(tf.keras.optimizers.Adam(lr), loss_fn)

def evaluate():
    conf = np.zeros((3, 3), np.int64); vl = []
    for i in range(0, len(xva), 16):
        lg = train_model.predict_on_batch(xva[i:i + 16].astype(np.float32) / 127.5 - 1.0); vl.append(float(loss_fn(yva[i:i + 16], lg)))
        p = lg.argmax(-1); t = yva[i:i + 16]; m = t != 255
        conf += np.bincount(t[m].astype(int) * 3 + p[m], minlength=9).reshape(3, 3)
    iou = np.diag(conf) / (conf.sum(0) + conf.sum(1) - np.diag(conf) + 1e-9)
    return iou, np.diag(conf).sum() / conf.sum(), float(np.mean(vl))

best = -1; t0 = time.time()
for ep in range(EPOCHS):
    h = train_model.fit(ds, epochs=1, verbose=0); iou, acc, vloss = evaluate(); miou = iou.mean()
    print(f"ep {ep+1}/{EPOCHS} loss {h.history['loss'][0]:.4f} vloss {vloss:.4f} val mIoU {miou:.4f} IoU[obst,agua,ceu] {np.round(iou,3)} acc {acc:.4f} t {time.time()-t0:.0f}s", flush=True)
    if miou > best: best = miou; base.save_weights(WOUT)
print("best val mIoU", best)
