"""[new code] Baseline B: w = m_host = 1[kappa >= tau] (spec 4.2, ORACLE=none)."""
from mt_oem.weighting.base import register


@register('none', needs_gt=False)
def host_threshold(y_hat, conf, m_host, meta, gt=None):
    return m_host.float()
