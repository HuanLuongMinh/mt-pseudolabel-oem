"""Probe diagnostics of the teacher (spec section 6 diag_log.csv; DESIGN section 6). Rank 0 only.

The ONLY place where ground truth of non-labeled images is read (probe = first DIAG_N images of design.txt, read in
'val' mode = whole image + GT). Nothing computed here goes back into the loss, the weights, t* or any checkpoint
choice. The global python / numpy / torch / cuda RNG states are saved before and restored after, and the probe has
its own DataLoader (num_workers=0, no shuffle), so turning the diagnostics on or off cannot change the training
stream (T10).

Definitions (boundary 0.95, valid = GT != 255, on the 4i+2 / 4j+2 grid of the full image):
    right = y_hat == GT ; wrong = y_hat != GT
    zone_conf_right  = kappa >= 0.95 & right      zone_conf_wrong   = kappa >= 0.95 & wrong   (zone 3)
    zone_unconf_right = kappa < 0.95 & right (zone 1)   zone_unconf_wrong = kappa < 0.95 & wrong (zone 2)
    used(thr) = kappa >= thr
    E1(thr) = #(wrong & used) / #wrong        E2(thr) = #(right & ~used) / #right
    prec_used(thr) = #(right & used) / #used ; per class c: restricted to y_hat == c
    t_oracle = argmin_j E1 + E2 over the 350-bin kappa histogram edges on [1/8, 1] (ties -> smallest edge)
    auroc_U = P(kappa_right > kappa_wrong) within kappa < 0.95 (histogram, ties in a bin count 1/2)

Provenance: the histogram functions (EDGES, bin_index, e1_e2_curve, tstar_oracle, auroc_hist) are copied from Huan's
own Offline/daw_offline/hist.py (no scipy needed here); grid() follows Offline/daw_offline/forward.py.
"""
import os
import time

import numpy as np
import torch

from mt_oem.engine.evaluate import predict_prob
from mt_oem.engine.run_context import CsvLog, rng_state, set_rng_state

IGNORE = 255
BOUNDARY = 0.95
FIXED_THRS = (0.80, 0.95)
THR_KEYS = ('used', '080', '095')       # diag_log.csv: E1_used, E2_used, E1_080, ... (VIZ / collect names)

# ---- copied from Offline/daw_offline/hist.py (Huan) -------------------------------------------------------------
NBINS = 350
LO, HI = 1.0 / 8.0, 1.0
EDGES = np.linspace(LO, HI, NBINS + 1)


def bin_index(kappa):
    k = np.asarray(kappa, dtype=np.float64)
    j = np.searchsorted(EDGES, k, side='right') - 1
    return np.clip(j, 0, NBINS - 1)


def histogram(kappa):
    j = bin_index(np.asarray(kappa).ravel())
    return np.bincount(j, minlength=NBINS).astype(np.int64)


def _counts_ge(h):
    h = np.asarray(h, dtype=np.float64)
    rc = np.cumsum(h[..., ::-1], axis=-1)[..., ::-1]
    return np.concatenate([rc, np.zeros(h.shape[:-1] + (1,))], axis=-1)


def _counts_lt(h):
    h = np.asarray(h, dtype=np.float64)
    return np.concatenate([np.zeros(h.shape[:-1] + (1,)), np.cumsum(h, axis=-1)], axis=-1)


def e1_e2_curve(h_right, h_wrong):
    hw = np.asarray(h_wrong, dtype=np.float64)
    hr = np.asarray(h_right, dtype=np.float64)
    nw = hw.sum(axis=-1, keepdims=True)
    nr = hr.sum(axis=-1, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        return _counts_ge(hw) / nw, _counts_lt(hr) / nr


def tstar_oracle(h_right, h_wrong):
    e1, e2 = e1_e2_curve(h_right, h_wrong)
    s = e1 + e2
    if not np.any(np.isfinite(s)):
        return None, None
    j = int(np.nanargmin(s))
    return float(EDGES[j]), j


def auroc_hist(h_pos, h_neg):
    hp = np.asarray(h_pos, dtype=np.float64)
    hn = np.asarray(h_neg, dtype=np.float64)
    neg_below = _counts_lt(hn)[..., :-1]
    num = np.sum(hp * (neg_below + 0.5 * hn), axis=-1)
    den = hp.sum(axis=-1) * hn.sum(axis=-1)
    with np.errstate(divide='ignore', invalid='ignore'):
        return num / den
# ------------------------------------------------------------------------------------------------------------------


def grid(x):
    """(..., H, W) -> rows / cols 4i+2 (Offline/daw_offline/forward.py)."""
    if x.shape[-2] < 3 or x.shape[-1] < 3:
        raise ValueError('image too small for the 4i+2 grid: %s' % (tuple(x.shape),))
    return x[..., 2::4, 2::4]


def _np(x):
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def _div(a, b):
    return float(a) / float(b) if b > 0 else float('nan')


class DiagAccumulator(object):
    """Pixel counts pooled over images. thresholds: dict name -> value (e.g. {'thr_used': t, '0.80': .8, ...})."""

    def __init__(self, thresholds, nclass=8, boundary=BOUNDARY):
        self.thr = dict(thresholds)
        self.nclass, self.boundary = nclass, boundary
        self.zones = np.zeros(4, np.int64)            # conf_right, unconf_right(z1), unconf_wrong(z2), conf_wrong(z3)
        self.n_right = self.n_wrong = 0
        self.used = {k: np.zeros(3, np.int64) for k in self.thr}            # used_right, used_wrong, used
        self.used_cls = {k: np.zeros((2, nclass), np.int64) for k in self.thr}   # [used&right, used] per y_hat class
        self.h_right = np.zeros(NBINS, np.int64)
        self.h_wrong = np.zeros(NBINS, np.int64)
        self.hU_right = np.zeros(NBINS, np.int64)
        self.hU_wrong = np.zeros(NBINS, np.int64)
        self.n_img = 0

    def add(self, conf, pred, gt):
        """conf float (any shape), pred / gt int of the same shape (already on the grid). GT 255 is ignored."""
        conf, pred, gt = _np(conf).astype(np.float32), _np(pred).astype(np.int64), _np(gt).astype(np.int64)
        valid = gt != IGNORE
        c, p, g = conf[valid], pred[valid], gt[valid]
        right = p == g
        wrong = ~right
        hi = c >= np.float32(self.boundary)
        self.zones += np.array([(hi & right).sum(), (~hi & right).sum(), (~hi & wrong).sum(), (hi & wrong).sum()],
                               np.int64)
        self.n_right += int(right.sum())
        self.n_wrong += int(wrong.sum())
        for k, t in self.thr.items():
            u = c >= np.float32(t)          # same float32 comparison as the training rule (conf >= float(t))
            self.used[k] += np.array([(u & right).sum(), (u & wrong).sum(), u.sum()], np.int64)
            self.used_cls[k][0] += np.bincount(p[u & right], minlength=self.nclass)[:self.nclass]
            self.used_cls[k][1] += np.bincount(p[u], minlength=self.nclass)[:self.nclass]
        self.h_right += histogram(c[right])
        self.h_wrong += histogram(c[wrong])
        self.hU_right += histogram(c[right & ~hi])
        self.hU_wrong += histogram(c[wrong & ~hi])
        self.n_img += 1

    def result(self, class_names=None):
        n_valid = int(self.zones.sum())
        z = self.zones
        out = {'n_img': self.n_img, 'n_valid': n_valid, 'n_right': self.n_right, 'n_wrong': self.n_wrong,
               'n_conf_right': int(z[0]), 'n_zone1': int(z[1]), 'n_zone2': int(z[2]), 'n_zone3': int(z[3]),
               'zone_conf_right': _div(z[0], n_valid), 'zone_unconf_right': _div(z[1], n_valid),
               'zone_unconf_wrong': _div(z[2], n_valid), 'zone_conf_wrong': _div(z[3], n_valid)}
        names = class_names or [str(i) for i in range(self.nclass)]
        for k in self.thr:
            ur, uw, u = self.used[k]
            out['E1_%s' % k] = _div(uw, self.n_wrong)
            out['E2_%s' % k] = _div(self.n_right - ur, self.n_right)
            out['prec_used_%s' % k] = _div(ur, u)
            out['frac_used_%s' % k] = _div(u, n_valid)
            for ci, cn in enumerate(names):
                out['prec_used_%s_%s' % (k, cn)] = _div(self.used_cls[k][0][ci], self.used_cls[k][1][ci])
        t_or, _ = tstar_oracle(self.h_right, self.h_wrong)
        out['t_oracle'] = t_or
        out['auroc_U'] = float(auroc_hist(self.hU_right, self.hU_wrong)) if (
            self.hU_right.sum() > 0 and self.hU_wrong.sum() > 0) else float('nan')
        return out


def diag_metrics(conf, pred, gt, thr, nclass=8, boundary=BOUNDARY):
    """One-shot metrics at a single threshold (keys E1_thr, E2_thr, prec_used_thr, zone counts). For tests (T13)."""
    acc = DiagAccumulator({'thr': thr}, nclass=nclass, boundary=boundary)
    acc.add(conf, pred, gt)
    r = acc.result()
    r.update({'E1': r['E1_thr'], 'E2': r['E2_thr'], 'prec_used': r['prec_used_thr']})
    return r


def diag_fields(class_names):
    cls = [c.replace(' ', '_') for c in class_names]
    f = ['iter', 'time_s', 'mode', 'n_img', 'n_valid', 'thr_used', 't_star', 'zone_conf_right', 'zone_unconf_right',
         'zone_unconf_wrong', 'zone_conf_wrong']
    for k in THR_KEYS:
        f += ['E1_%s' % k, 'E2_%s' % k, 'frac_used_%s' % k]
    f += ['t_oracle', 'auroc_U', 'prec_used', 'prec_used_080', 'prec_used_095']
    f += ['prec_used_%s' % c for c in cls]
    return f


@torch.no_grad()
def run_diag(teacher, loader, it, thr_used, t_star, device, amp, nclass, class_names, csv_path, mode='original',
             window=512, logger=None):
    """Rank 0: teacher forward on every probe image, metrics, one row in diag_log.csv. Returns the row."""
    st = rng_state()
    was_training = teacher.training
    t0 = time.time()
    try:
        teacher.eval()
        thrs = {'used': float(thr_used), '080': 0.80, '095': 0.95}
        acc = DiagAccumulator(thrs, nclass=nclass)
        used_mode = mode
        for batch in loader:
            img = batch['img'].to(device, non_blocking=True)
            gt = batch['mask']
            try:
                prob = predict_prob(teacher, img, used_mode, nclass, window=window, amp=amp)
            except torch.cuda.OutOfMemoryError:
                prob = None
            if prob is None:                       # retry outside the except block (as B's run_eval)
                torch.cuda.empty_cache()
                used_mode = 'sliding_window'
                prob = predict_prob(teacher, img, used_mode, nclass, window=window, amp=amp)
            conf, pred = prob.max(dim=1)
            acc.add(grid(conf[0]), grid(pred[0]), grid(gt[0]))
            del prob
        r = acc.result(class_names=[c.replace(' ', '_') for c in class_names])
    finally:
        set_rng_state(st)
        teacher.train(was_training)
    row = dict(r)
    row.update({'iter': it, 'time_s': time.time() - t0, 'mode': used_mode, 'thr_used': float(thr_used),
                't_star': t_star, 'prec_used': r['prec_used_used']})
    for c in class_names:
        cn = c.replace(' ', '_')
        row['prec_used_%s' % cn] = r['prec_used_used_%s' % cn]
    CsvLog(csv_path, diag_fields(class_names)).write(row)
    if logger is not None:
        logger.info('[diag it %d | %d img | %.0f s] thr %.4f | zones CR %.3f UR(1) %.3f UW(2) %.3f CW(3) %.3f | '
                    'E1/E2 @thr %.3f/%.3f @.80 %.3f/%.3f @.95 %.3f/%.3f | t_oracle %s | AUROC_U %.3f | prec %.3f' % (
                        it, r['n_img'], row['time_s'], thr_used, r['zone_conf_right'], r['zone_unconf_right'],
                        r['zone_unconf_wrong'], r['zone_conf_wrong'], r['E1_used'], r['E2_used'],
                        r['E1_080'], r['E2_080'], r['E1_095'], r['E2_095'],
                        ('%.4f' % r['t_oracle']) if r['t_oracle'] is not None else '-', r['auroc_U'],
                        r['prec_used_used']))
    return row


def truncate_diag(csv_path, class_names, keep_until):
    """On resume drop diag rows written after the checkpoint (they will be written again)."""
    if os.path.exists(csv_path):
        CsvLog(csv_path, diag_fields(class_names)).truncate(lambda r: int(r['iter']) <= keep_until)
