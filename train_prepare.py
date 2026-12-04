"""Prepara MaSTr1325 -> data/mastr_WxH.npz (imagens uint8, máscaras uint8: 0 obst,1 água,2 céu,255 ignorar).
Split por BLOCOS contíguos (frames vizinhos são quase iguais): últimos 10% = validação."""
import glob, os, numpy as np
from PIL import Image
from cfg import W, H, NPZ
ims = sorted(glob.glob("data/mastr1325/images/*.jpg"))
X = np.zeros((len(ims), H, W, 3), np.uint8); Y = np.zeros((len(ims), H, W), np.uint8)
vals = set()
for i, p in enumerate(ims):
    X[i] = np.asarray(Image.open(p).convert("RGB").resize((W, H), Image.BILINEAR))
    m = np.asarray(Image.open(p.replace("images", "masks").replace(".jpg", "m.png")))
    vals |= set(np.unique(m).tolist())
    m = Image.fromarray(m).resize((W, H), Image.NEAREST); m = np.asarray(m)
    Y[i] = np.where(m == 4, 255, np.minimum(m, 2))
print("valores nas máscaras originais:", sorted(vals))
n_val = len(ims) // 10
print("treino", len(ims) - n_val, "val", n_val, "| proporção de classes:", {c: round(float((Y == c).mean()), 3) for c in (0, 1, 2, 255)})
np.savez_compressed(NPZ, xtr=X[:-n_val], ytr=Y[:-n_val], xva=X[-n_val:], yva=Y[-n_val:])
