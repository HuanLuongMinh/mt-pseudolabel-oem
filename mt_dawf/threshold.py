"""Adaptive threshold t* of DAWF (spec section 3 step 1 and section 4; DESIGN section 2).

Pure functions + a small state object; no torch.distributed here (the caller all_reduces the 6 moments).

Provenance: `moments_to_stats` and the A, B, C, Delta of `tstar_stable` follow Huan's own
Offline/daw_offline/formulas.py (`unbiased_stats`, `tstar_quadratic`), rewritten for the numerically stable root of
spec section 4 (no eps anywhere, no linear-limit branch: the stable form already handles A = 0 when B >= 0).
Not copied from yuisuen/DAW.

Formulas (sigma^2 = variance, alpha = 1, nclass = 8):
    A = s+^2 - s-^2
    B = 2 (mu+ s-^2 - mu- s+^2)
    C = mu-^2 s+^2 - mu+^2 s-^2 + s+^2 s-^2 (ln(s-^2 / s+^2) - 2 ln alpha)
    Delta = B^2 - 4AC ; Delta <= 0 -> no root (keep the previous t*)
    r = sqrt(Delta);  t = -2C / (B + r)  if B >= 0  else  (-B + r) / (2A)      (same root as (-B + r) / (2A))
    t clamped to [1/nclass, 1]
"""
import math

import torch

NCLASS = 8
IGNORE = 255


# ---------------------------------------------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def group_moments(conf, y_hat, y, ignore=IGNORE):
    """(n+, sum k+, sum k+^2, n-, sum k-, sum k-^2) in float64 on conf's device.

    + = teacher right (y_hat == y), - = teacher wrong (y_hat != y); pixels with y == ignore are dropped.
    """
    valid = y != ignore
    right = (y_hat == y) & valid
    wrong = (y_hat != y) & valid
    c = conf.detach().to(torch.float64)
    c2 = c * c
    rf, wf = right.to(torch.float64), wrong.to(torch.float64)
    return torch.stack([rf.sum(), (c * rf).sum(), (c2 * rf).sum(),
                        wf.sum(), (c * wf).sum(), (c2 * wf).sum()])


def moments_to_stats(n, s1, s2):
    """(mu, unbiased variance) from (count, sum, sum of squares); None if n < 2.

    var = (s2 - n mu^2) / (n - 1). A tiny negative value from float64 cancellation (all values equal) is set to 0:
    a variance cannot be negative; this is not an eps (positive variances are never changed).
    """
    n, s1, s2 = float(n), float(s1), float(s2)
    if not n >= 2:
        return None
    mu = s1 / n
    var = (s2 - n * mu * mu) / (n - 1.0)
    return mu, max(var, 0.0)


# ---------------------------------------------------------------------------------------------------------------
# t*
# ---------------------------------------------------------------------------------------------------------------
def tstar_stable(mu_p, var_p, mu_n, var_n, nclass=NCLASS, alpha=1.0):
    """Gaussian intersection t* (stable root form of spec section 4), float64, no eps.

    Returns dict(ok, t, t_raw, A, B, C, delta, clamped, reason). ok=False -> the caller keeps the previous t*:
      'delta<=0'          no real intersection
      'A=0,B<0'           only reachable with A == 0 exactly and B < 0: the selected root is at infinity
      'var<=0' / 'non-finite'   degenerate input
    """
    out = dict(ok=False, t=None, t_raw=None, A=None, B=None, C=None, delta=None, clamped=False, reason=None)
    vals = (mu_p, var_p, mu_n, var_n)
    if any(v is None or not math.isfinite(float(v)) for v in vals):
        out['reason'] = 'non-finite'
        return out
    mu_p, var_p, mu_n, var_n = (float(v) for v in vals)
    if var_p <= 0.0 or var_n <= 0.0:
        out['reason'] = 'var<=0'
        return out
    A = var_p - var_n
    B = 2.0 * (mu_p * var_n - mu_n * var_p)
    C = mu_n * mu_n * var_p - mu_p * mu_p * var_n + var_p * var_n * (math.log(var_n / var_p) - 2.0 * math.log(alpha))
    delta = B * B - 4.0 * A * C
    out.update(A=A, B=B, C=C, delta=delta)
    if not delta > 0.0:
        out['reason'] = 'delta<=0'
        return out
    r = math.sqrt(delta)
    if B >= 0.0:
        t_raw = -2.0 * C / (B + r)          # B + r > 0 because delta > 0
    elif A != 0.0:
        t_raw = (-B + r) / (2.0 * A)
    else:
        out['reason'] = 'A=0,B<0'
        return out
    lo = 1.0 / nclass
    t = min(max(t_raw, lo), 1.0)
    out.update(ok=True, t=t, t_raw=t_raw, clamped=(t != t_raw))
    return out


# ---------------------------------------------------------------------------------------------------------------
# state
# ---------------------------------------------------------------------------------------------------------------
class ThresholdState(object):
    """EMA of (mu, var) of the right / wrong teacher confidences on labeled crops, and t*.

    update() order (DESIGN 2): (1) every group with n >= min_group: mu <- m mu + (1-m) mu_hat,
    var <- m var + (1-m) var_hat; (2) ALWAYS recompute t* from the current (mu, var) (also when both groups were
    skipped); Delta <= 0 (or no valid root) -> keep the previous t*, n_delta_le0 += 1.
    """

    FIELDS = ('nclass', 'm', 'min_group', 'alpha', 'mu_pos', 'var_pos', 'mu_neg', 'var_neg', 't', 'n_updates',
              'n_delta_le0', 'n_clamped', 'n_skip_pos', 'n_skip_neg', 'last_n_pos', 'last_n_neg', 't_outside_mu',
              'last_ok', 'last_clamped', 'last_reason')

    def __init__(self, nclass=NCLASS, m=0.99, min_group=10, init_mu=None, init_var=0.5, init_t=0.95, alpha=1.0):
        self.nclass, self.m, self.min_group, self.alpha = int(nclass), float(m), int(min_group), float(alpha)
        mu0 = 1.0 / nclass if init_mu is None else float(init_mu)
        self.mu_pos = self.mu_neg = mu0
        self.var_pos = self.var_neg = float(init_var)
        self.t = float(init_t)
        self.n_updates = self.n_delta_le0 = self.n_clamped = self.n_skip_pos = self.n_skip_neg = 0
        self.last_n_pos = self.last_n_neg = 0.0
        self.t_outside_mu = 0
        self.last_ok, self.last_clamped, self.last_reason = None, False, None

    # -- core ------------------------------------------------------------------------------------------------
    def update(self, moments6):
        """moments6: (n+, s1+, s2+, n-, s1-, s2-) summed over all ranks (tensor or sequence). Returns info dict."""
        if isinstance(moments6, torch.Tensor):
            mom = [float(v) for v in moments6.detach().to('cpu', torch.float64).tolist()]
        else:
            mom = [float(v) for v in moments6]
        n_p, n_n = mom[0], mom[3]
        sp = moments_to_stats(*mom[0:3]) if n_p >= self.min_group else None
        sn = moments_to_stats(*mom[3:6]) if n_n >= self.min_group else None
        self.last_n_pos, self.last_n_neg = n_p, n_n
        return self._update_stats(sp, sn)

    def update_from_stats(self, mu_p, var_p, mu_n, var_n):
        """Same update with batch (mu_hat, var_hat) given directly (T5 simulation; both groups used)."""
        return self._update_stats((float(mu_p), float(var_p)), (float(mu_n), float(var_n)))

    def _update_stats(self, sp, sn):
        m = self.m
        if sp is not None:
            self.mu_pos = m * self.mu_pos + (1.0 - m) * sp[0]
            self.var_pos = m * self.var_pos + (1.0 - m) * sp[1]
        else:
            self.n_skip_pos += 1
        if sn is not None:
            self.mu_neg = m * self.mu_neg + (1.0 - m) * sn[0]
            self.var_neg = m * self.var_neg + (1.0 - m) * sn[1]
        else:
            self.n_skip_neg += 1
        res = tstar_stable(self.mu_pos, self.var_pos, self.mu_neg, self.var_neg, self.nclass, self.alpha)
        self.n_updates += 1
        self.last_ok, self.last_clamped, self.last_reason = res['ok'], bool(res['clamped']), res['reason']
        if res['ok']:
            self.t = float(res['t'])
            if res['clamped']:
                self.n_clamped += 1
        else:
            self.n_delta_le0 += 1
        # spec: 1 if t* outside [mu-, mu+]; an empty interval (mu- > mu+) counts as outside
        self.t_outside_mu = 0 if self.mu_neg <= self.t <= self.mu_pos else 1
        return {'ok': res['ok'], 'clamped': bool(res['clamped']), 'reason': res['reason'], 'used_pos': sp is not None,
                'used_neg': sn is not None, 'mu_hat_pos': sp[0] if sp else None, 'var_hat_pos': sp[1] if sp else None,
                'mu_hat_neg': sn[0] if sn else None, 'var_hat_neg': sn[1] if sn else None,
                'A': res['A'], 'B': res['B'], 'C': res['C'], 'delta': res['delta'], 't_raw': res['t_raw'],
                't': self.t}

    # -- serialisation ---------------------------------------------------------------------------------------
    def snapshot(self):
        return {k: getattr(self, k) for k in ('t', 'mu_pos', 'var_pos', 'mu_neg', 'var_neg', 'n_delta_le0',
                                              'n_clamped', 'n_skip_pos', 'n_skip_neg', 't_outside_mu', 'n_updates')}

    def state_dict(self):
        return {k: getattr(self, k) for k in self.FIELDS}

    def load_state_dict(self, d):
        for k in self.FIELDS:
            if k in d:
                setattr(self, k, d[k])
        return self

    def __repr__(self):
        return 'ThresholdState(t=%.6f, mu+=%.6f, var+=%.6g, mu-=%.6f, var-=%.6g, updates=%d)' % (
            self.t, self.mu_pos, self.var_pos, self.mu_neg, self.var_neg, self.n_updates)
