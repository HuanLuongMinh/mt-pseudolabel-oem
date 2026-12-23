"""[new code] mIoU by accumulating per-class intersection / union over a whole set (spec 0.1: written new).

    cm[g, p] = number of valid pixels with ground truth g predicted as p   (gt = 255 is ignored)
    IoU_c = cm[c, c] / (sum_p cm[c, p] + sum_g cm[g, c] - cm[c, c])
    mIoU  = mean of IoU_c over the classes whose union > 0 (a class absent from both the ground truth and the
            predictions of the evaluated set has an undefined IoU and is left out; README "mIoU").
On the full OEM val set every class is present, so this equals the plain mean over the 8 classes.
"""
import numpy as np
import torch


def confusion(pred, gt, nclass, ignore=255):
    """pred, gt: integer tensors/arrays of the same shape -> (nclass, nclass) int64 numpy array."""
    if torch.is_tensor(pred):
        pred, gt = pred.reshape(-1).long(), gt.reshape(-1).long()
        valid = gt != ignore
        idx = gt[valid] * nclass + pred[valid]
        return torch.bincount(idx, minlength=nclass * nclass).reshape(nclass, nclass).cpu().numpy().astype(np.int64)
    pred, gt = np.asarray(pred).reshape(-1).astype(np.int64), np.asarray(gt).reshape(-1).astype(np.int64)
    valid = gt != ignore
    idx = gt[valid] * nclass + pred[valid]
    return np.bincount(idx, minlength=nclass * nclass).reshape(nclass, nclass).astype(np.int64)


def iou_per_class(cm):
    cm = np.asarray(cm, dtype=np.float64)
    inter = np.diag(cm)
    union = cm.sum(0) + cm.sum(1) - inter
    iou = np.full(cm.shape[0], np.nan)
    ok = union > 0
    iou[ok] = inter[ok] / union[ok]
    return iou


def miou(cm):
    """mIoU in percent (nan if no class has a union)."""
    iou = iou_per_class(cm)
    return float(100.0 * np.nanmean(iou)) if np.isfinite(iou).any() else float('nan')
