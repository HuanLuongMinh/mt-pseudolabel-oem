"""T7 - weight_fn: fixed 0.95 (B), fixed 0.80 (TAU080), dawf (t* = 0.6935); padding -> 0 via B's apply_weight_fn;
fixed 0.95 == m_host bit for bit; boundary kappa == threshold is used (>=)."""
import pytest
import torch

from _dawf_helpers import LogitsIdentity, unlabeled_example_batch, labeled_example_batch
from mt_dawf.rules import DawfRule, FixedRule, make_rule
from mt_dawf.threshold import ThresholdState
from mt_oem.engine.losses import mt_losses, teacher_targets
from mt_oem.weighting.base import apply_weight_fn


def _rules(J):
    st = ThresholdState(nclass=J['C'])
    st.t = J['T4']['t']
    return st, {'fixed_0.95': make_rule('fixed', 0.95, None), 'fixed_0.80': make_rule('fixed', 0.80, None),
                'dawf': make_rule('dawf', 0.95, st)}


def test_T07_three_rules_with_padding(J):
    k = torch.tensor(J['T6']['mix_k'], dtype=torch.float32)[None]
    y = torch.tensor(J['T6']['mix_y'])[None]
    pad = torch.tensor(J['T6']['U1_pad']).bool()[None]
    m = (k >= 0.95).float()
    _, rules = _rules(J)
    for name, rule in rules.items():
        assert rule.needs_gt is False and rule.weight_name in ('fixed', 'dawf')
        w = apply_weight_fn(rule, y, k, m, {}, pad)
        assert w.dtype == torch.float32
        assert w[0].int().tolist() == J['T7'][name], name
        assert float(w[pad].sum()) == 0.0
        # (2,2) has kappa 0.91 >= 0.80 and >= t*: for those rules only the padding makes it 0
        if rule.threshold() <= 0.91:
            assert float(rule(y, k, m, {})[0, 2, 2]) == 1.0


def test_T07_through_mt_losses(J):
    teacher, student = LogitsIdentity(), LogitsIdentity()
    st, rules = _rules(J)
    for name, rule in rules.items():
        _, _, aux = mt_losses(student, teacher, labeled_example_batch(J), unlabeled_example_batch(J), rule, 0.95,
                              False, torch.device('cpu'))
        assert aux['w'][0].int().tolist() == J['T7'][name], name
        om = (~aux['pad'][0]).float()
        assert abs(float((aux['w'][0] * om).sum() / om.sum()) - sum(map(sum, J['T7'][name])) / J['T8']['omega']) < 1e-6


def test_T07_fixed095_equals_m_host_bitwise():
    g = torch.Generator().manual_seed(0)
    conf = torch.rand(4, 33, 35, generator=g) * 0.2 + 0.85
    v95 = torch.tensor(0.95, dtype=torch.float32)
    conf[0, :3] = v95                                         # exact boundary values
    conf[1, :3] = torch.nextafter(v95, torch.tensor(0.0))
    conf[2, :3] = torch.nextafter(v95, torch.tensor(1.0))
    logits = torch.log(torch.stack([conf, 1 - conf], 1))
    y_hat, c, m_host = teacher_targets(LogitsIdentity(), logits, 0.95, False)   # B's m_host
    pad = torch.zeros_like(y_hat, dtype=torch.bool)
    pad[:, :, -2:] = True
    w = apply_weight_fn(FixedRule(0.95), y_hat, c, m_host, {}, pad)
    assert torch.equal(w, m_host.masked_fill(pad, 0.0))
    assert torch.equal(FixedRule(0.95)(y_hat, c, m_host, {}), m_host)
    assert torch.equal(FixedRule(0.95)(y_hat, conf, m_host, {}), (conf >= 0.95).float())


@pytest.mark.parametrize('t', [0.95, 0.80, 0.6934808650485618, 0.125, 1.0])
def test_T07_boundary_kappa_equal_threshold(t):
    t32 = torch.tensor(t, dtype=torch.float32)
    below = torch.nextafter(t32, torch.tensor(0.0))
    conf = torch.stack([t32, below]).view(1, 1, 2)
    y = torch.zeros(1, 1, 2, dtype=torch.long)
    pad = torch.zeros(1, 1, 2, dtype=torch.bool)
    st = ThresholdState()
    st.t = float(t32)                         # t* exactly representable in float32 -> kappa == t* is used
    for rule in (FixedRule(float(t32)), DawfRule(st)):
        w = apply_weight_fn(rule, y, conf, conf, {}, pad)
        assert w[0, 0].tolist() == [1.0, 0.0], (t, rule)
    # python-float threshold (fp64 value): compared in conf's float32, as documented in rules.py / DESIGN 3
    st.t = float(t)
    w = DawfRule(st)(y, conf, conf, {})
    assert w[0, 0, 0].item() == float(conf[0, 0, 0] >= torch.tensor(t, dtype=torch.float32))


def test_T07_dawf_reads_state_at_call_time(J):
    st = ThresholdState(nclass=3)
    rule = DawfRule(st)
    k = torch.tensor(J['T6']['mix_k'], dtype=torch.float32)[None]
    st.t = 0.95
    a = rule(None, k, None, {}).sum().item()
    st.t = J['T4']['t']
    b = rule(None, k, None, {}).sum().item()
    assert a < b and rule.threshold() == J['T4']['t']
