"""Spec 8 item 11: the new mIoU equals a brute-force numpy count over the whole set, with ignore pixels."""
import numpy as np
import torch

from mt_oem.engine.metrics import confusion, iou_per_class, miou


def brute_force(preds, gts, nclass):
    inter = np.zeros(nclass)
    union = np.zeros(nclass)
    for p, g in zip(preds, gts):
        valid = g != 255
        for c in range(nclass):
            inter[c] += np.sum((p == c) & (g == c) & valid)
            union[c] += np.sum(((p == c) | (g == c)) & valid)
    iou = np.array([inter[c] / union[c] if union[c] > 0 else np.nan for c in range(nclass)])
    return iou, 100 * np.nanmean(iou)


def test_miou_matches_brute_force_with_ignore():
    rs = np.random.RandomState(0)
    nclass = 8
    preds, gts = [], []
    for _ in range(6):
        h, w = rs.randint(20, 60, size=2)
        g = rs.randint(0, nclass, size=(h, w))
        g[rs.rand(h, w) < 0.2] = 255
        p = np.where(rs.rand(h, w) < 0.6, g, rs.randint(0, nclass, size=(h, w)))
        p[p == 255] = 0
        preds.append(p)
        gts.append(g)
    cm = sum(confusion(torch.from_numpy(p), torch.from_numpy(g), nclass) for p, g in zip(preds, gts))
    cm_np = sum(confusion(p, g, nclass) for p, g in zip(preds, gts))
    assert (cm == cm_np).all()
    iou, m = brute_force(preds, gts, nclass)
    assert np.allclose(iou_per_class(cm), iou, equal_nan=True)
    assert abs(miou(cm) - m) < 1e-9


def test_absent_class_is_excluded_not_zero():
    g = np.array([[0, 0, 1, 1], [0, 0, 1, 255]])
    p = np.array([[0, 0, 1, 0], [0, 0, 1, 3]])
    cm = confusion(p, g, 4)
    iou = iou_per_class(cm)
    assert np.isnan(iou[2]) and np.isnan(iou[3])               # class 2: never present; 3 only on ignore pixel
    assert abs(miou(cm) - 100 * np.mean([4 / 5, 2 / 3])) < 1e-9
    # a class predicted but absent from GT has IoU 0 and IS counted
    p2 = p.copy()
    p2[0, 0] = 2
    assert iou_per_class(confusion(p2, g, 4))[2] == 0.0
