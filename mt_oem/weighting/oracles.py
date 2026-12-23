"""[new code] Diagnostic oracles O1-O3 (spec 4.2). They read the hidden GT of the unlabeled crop.

    o1: m_host * 1[y_hat = gt]                     remove confident-but-wrong    (ceiling of problem 1)
    o2: m_host + (1 - m_host) * 1[y_hat = gt]      add unconfident-but-right     (ceiling of problem 2)
    o3: 1[y_hat = gt]                              both                          (ceiling of a perfect arbiter)

Pixels with gt = 255 (unknown / padding) keep the baseline weight m_host: neither right nor wrong.
They only re-weight: the label stays y_hat.
"""
import torch

from mt_oem.weighting.base import register

IGNORE = 255


def _right(y_hat, gt):
    return (y_hat == gt).float()


def _keep_baseline_on_ignore(w, m_host, gt):
    return torch.where(gt == IGNORE, m_host.float(), w)


@register('o1', needs_gt=True)
def oracle_o1(y_hat, conf, m_host, meta, gt=None):
    m = m_host.float()
    return _keep_baseline_on_ignore(m * _right(y_hat, gt), m, gt)


@register('o2', needs_gt=True)
def oracle_o2(y_hat, conf, m_host, meta, gt=None):
    m = m_host.float()
    return _keep_baseline_on_ignore(m + (1.0 - m) * _right(y_hat, gt), m, gt)


@register('o3', needs_gt=True)
def oracle_o3(y_hat, conf, m_host, meta, gt=None):
    m = m_host.float()
    return _keep_baseline_on_ignore(_right(y_hat, gt), m, gt)
