"""weight_fn objects for B's socket (mt_oem.weighting.base.apply_weight_fn; DESIGN section 3).

The socket signature is unchanged: weight_fn(y_hat, conf, m_host, meta[, gt]) -> (B,H,W) float. Both rules have
needs_gt = False, so apply_weight_fn never passes the hidden GT (and asserts it is None). Padding is forced to 0
by apply_weight_fn itself.

Comparison precision: `conf >= float(t)`. conf is float32 and t is a python float (float64 value). PyTorch compares a
tensor with a python scalar in the tensor's dtype (the scalar is a "wrapped number" and does not promote), i.e. t is
rounded to float32 first. With t = 0.95 this is exactly B's `(conf >= tau).float()` in teacher_targets, so
`fixed` with TAU = 0.95 gives w == m_host bit for bit (T12).
"""
from mt_dawf import VERSION


class FixedRule(object):
    weight_name = 'fixed'
    needs_gt = False
    version = VERSION

    def __init__(self, tau):
        self.tau = float(tau)

    def threshold(self):
        return self.tau

    def __call__(self, y_hat, conf, m_host, meta, gt=None):
        assert gt is None, 'fixed rule must not receive the hidden GT'
        return (conf >= float(self.tau)).float()

    def __repr__(self):
        return 'FixedRule(tau=%g)' % self.tau


class DawfRule(object):
    """w = 1[kappa >= t*], t* read from the shared ThresholdState at call time (same iteration as step 1)."""
    weight_name = 'dawf'
    needs_gt = False
    version = VERSION

    def __init__(self, state):
        self.state = state

    def threshold(self):
        return float(self.state.t)

    def __call__(self, y_hat, conf, m_host, meta, gt=None):
        assert gt is None, 'dawf rule must not receive the hidden GT'
        return (conf >= float(self.state.t)).float()

    def __repr__(self):
        return 'DawfRule(t=%.6f)' % self.state.t


def make_rule(weight_rule, tau, state):
    if weight_rule == 'fixed':
        return FixedRule(tau)
    if weight_rule == 'dawf':
        if state is None:
            raise ValueError('dawf rule needs a ThresholdState')
        return DawfRule(state)
    raise ValueError('unknown WEIGHT_RULE %r (fixed | dawf)' % weight_rule)
