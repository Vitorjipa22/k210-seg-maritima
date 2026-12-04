"""MobileNetV1 (alpha=0.5, 240x320) com cabeça de segmentação KPU-friendly -> TFLite float32.

Saída: stride 16 (15x20), 3 canais (obstáculo/água/céu). Upsample + argmax ficam na CPU.
Uso: python model/build_model.py [--weights imagenet|none] [--out model/model.tflite]
"""
import argparse
import numpy as np
import tensorflow as tf

import os
H, W = int(os.environ.get("MODEL_H", 240)), int(os.environ.get("MODEL_W", 320))
ALPHA, NCLS = float(os.environ.get("MODEL_ALPHA", 0.5)), 3


def build(weights=None):
    tf.keras.utils.set_random_seed(0)  # cabeça reproduzível: tflite e kmodel precisam vir do mesmo modelo
    base = tf.keras.applications.MobileNet(
        input_shape=(H, W, 3), alpha=ALPHA, include_top=False, weights=weights
    )
    # conv_pw_11_relu = saída do bloco 11 (stride 16, antes do último stride-2)
    feat = base.get_layer("conv_pw_11_relu").output
    out = tf.keras.layers.Conv2D(NCLS, 1, name="seg_head")(feat)  # logits, sem ativação
    return tf.keras.Model(base.input, out, name="mnv1_seg")


def export_tflite(model, path):
    conv = tf.lite.TFLiteConverter.from_keras_model(model)  # float32, sem quantização
    open(path, "wb").write(conv.convert())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="none")
    ap.add_argument("--out", default="model/model.tflite")
    a = ap.parse_args()
    m = build(None if a.weights == "none" else a.weights)
    m.summary(line_length=100)
    export_tflite(m, a.out)

    it = tf.lite.Interpreter(model_path=a.out)
    it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    x = np.random.rand(1, H, W, 3).astype(np.float32) * 2 - 1
    it.set_tensor(i["index"], x)
    it.invoke()
    y = it.get_tensor(o["index"])
    print("in", i["shape"], "out", o["shape"], "nan:", bool(np.isnan(y).any()))
