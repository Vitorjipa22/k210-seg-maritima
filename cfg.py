"""Resolução do modelo atual (stride 16). Troque aqui ou via MODEL_W/MODEL_H."""
import os
import k210util  # noqa: F401  (muda para a raiz do repo e força UTF-8)
W, H = int(os.environ.get("MODEL_W", 224)), int(os.environ.get("MODEL_H", 160))
OW, OH = W // 16, H // 16
NPZ = f"data/mastr_{W}x{H}.npz"
