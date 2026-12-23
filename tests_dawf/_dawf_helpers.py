"""Helpers of the T1-T13 tests (not collected by pytest). Builds the tensors of the worked example
(notes/MT_R101_DAWF_train-vi-du-nho.md) so that B's own functions (teacher_targets, mix_by_box, mt_losses) can be
called on them: a model that returns its input as logits + inputs = log-probabilities chosen so that softmax gives
exactly the example's kappa / p^s (up to float32 rounding)."""
import math

import torch
import torch.nn as nn


class LogitsIdentity(nn.Module):
    """forward(x) = x: the 'image' IS the logit map (B, C, H, W). One dummy parameter so optimisers / grads work."""

    def __init__(self):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(()))
        self.register_buffer('bn_like', torch.ones(3))

    def forward(self, x):
        return x + 0.0 * self.dummy


class TinySeg(nn.Module):
    """Same pattern as B's tools/tests/test_mt.py TinySeg (conv + BN + head)."""

    def __init__(self, nclass=8, cin=3):
        super().__init__()
        self.backbone = nn.Sequential(nn.Conv2d(cin, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU())
        self.head = nn.Conv2d(8, nclass, 1)

    def forward(self, x):
        return self.head(self.backbone(x))


def logit_vec(p, cls, C):
    """log-prob vector with probability p on class cls and (1-p)/(C-1) on the others (p > 1/C required)."""
    assert p > 1.0 / C, (p, C)
    q = (1.0 - p) / (C - 1)
    return [math.log(p) if c == cls else math.log(q) for c in range(C)]


def logit_map(P, Y, C):
    """P, Y: H x W lists (prob of class Y) -> (C, H, W) float32 logits."""
    H, W = len(P), len(P[0])
    out = torch.zeros(C, H, W, dtype=torch.float32)
    for i in range(H):
        for j in range(W):
            out[:, i, j] = torch.tensor(logit_vec(P[i][j], Y[i][j], C), dtype=torch.float32)
    return out


def labeled_gpu_batch(J, g, width=6):
    """Labeled crop of GPU g of T1: 1 x C x 1 x width logits (teacher sees them as its output) + GT mask.

    pixels: kpos (y_hat = y = 1), kneg (y_hat = 0, y = 1), on GPU 0 also the ignored pixel (kappa 0.99, GT 255);
    the remaining pixels are filler with GT 255 (ignored too)."""
    C = J['C']
    kp, kn = J['T1_T2']['kpos'][g], J['T1_T2']['kneg'][g]
    P, Yh, Y = [], [], []
    for k in kp:
        P.append(k); Yh.append(1); Y.append(1)
    for k in kn:
        P.append(k); Yh.append(0); Y.append(1)
    if g == 0:
        for k in J['T1_T2']['ignored_255']:
            P.append(k); Yh.append(1); Y.append(255)
    while len(P) < width:
        P.append(0.9); Yh.append(2); Y.append(255)
    assert len(P) == width
    img = logit_map([P], [Yh], C)[None]                 # (1, C, 1, W)
    mask = torch.tensor([Y], dtype=torch.long)[None]     # (1, 1, W)
    return {'img': img, 'mask': mask}


def unlabeled_example_batch(J, pad_u1=None, pad_u2=None, box1=None):
    """Batch [U1, U2] of T6 as teacher logits (img_w), CutMix box of sample 0 = column 0 (taken from U2 = flip(0)).

    img_s = student logits chosen so that the MIXED sample 0 has p^s[y_hat_mix] = ps_yhat of T8."""
    C = J['C']
    T6 = J['T6']
    u1 = logit_map(T6['U1_k'], T6['U1_y'], C)
    u2 = logit_map(T6['U2_k'], T6['U2_y'], C)
    img_w = torch.stack([u1, u2])
    s_mix = logit_map(J['T8']['ps_yhat'], T6['mix_y'], C)            # wanted student logits on mixed sample 0
    img_s = torch.zeros(2, C, 3, 3)
    img_s[0] = s_mix
    img_s[1] = s_mix                                                  # column 0 of sample 1 feeds sample 0's box
    box = torch.zeros(2, 3, 3)
    box[0, :, 0] = 1
    if box1 is not None:
        box[1] = torch.as_tensor(box1, dtype=torch.float32)
    pad = torch.zeros(2, 3, 3, dtype=torch.bool)
    pad[0] = torch.tensor(T6['U1_pad'] if pad_u1 is None else pad_u1).bool()
    if pad_u2 is not None:
        pad[1] = torch.tensor(pad_u2).bool()
    return {'img_w': img_w, 'img_s': img_s, 'pad': pad, 'cutmix': box,
            'meta': {'id': ['U1.tif', 'U2.tif'], 'index': torch.arange(2)}}


def labeled_example_batch(J):
    """1 x C x 3 x 3 student logits with p^s(GT) = ps_labeled_gt (GT class 0 everywhere) -> L_sup of T8."""
    C = J['C']
    p = J['T8']['ps_labeled_gt']
    P = [p[0:3], p[3:6], p[6:9]]
    Y = [[0] * 3 for _ in range(3)]
    return {'img': logit_map(P, Y, C)[None], 'mask': torch.zeros(1, 3, 3, dtype=torch.long)}
