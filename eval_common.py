import numpy as np, tensorflow as tf
from cfg import H, W, OH, OW, NPZ
def up_argmax(logits):                       # logits (N,12,16,3) -> classe por pixel (N,192,256); upsample bilinear na CPU/host
    return tf.image.resize(logits, (H, W), "bilinear").numpy().argmax(-1)
def confusion(pred, gt):
    m = gt != 255
    return np.bincount(gt[m].astype(int) * 3 + pred[m], minlength=9).reshape(3, 3)
def metrics(conf):
    iou = np.diag(conf) / (conf.sum(0) + conf.sum(1) - np.diag(conf) + 1e-9)
    return {"mIoU": float(iou.mean()), "IoU_obstaculo": float(iou[0]), "IoU_agua": float(iou[1]), "IoU_ceu": float(iou[2]),
            "acc_pixel": float(np.diag(conf).sum() / conf.sum())}
