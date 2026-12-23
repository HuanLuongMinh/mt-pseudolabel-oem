"""Quick self-checks of the CORE modules against the JSON block of notes/MT_R101_DAWF_train-vi-du-nho.md.
(The full T1-T13 suite is written separately; this file only guards the formulas.)"""
import json
import os
import re

import pytest
import torch

from mt_dawf.diag import diag_metrics
from mt_dawf.rules import make_rule
from mt_dawf.threshold import ThresholdState, group_moments, moments_to_stats, tstar_stable
from mt_oem.weighting.base import apply_weight_fn

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')


@pytest.fixture(scope='module')
def J():
    txt = open(os.path.join(ROOT, 'notes', 'MT_R101_DAWF_train-vi-du-nho.md'), encoding='utf-8').read()
    return json.loads(re.findall(r'```json\n(.*?)```', txt, re.S)[-1])


def _old_state(J, min_group):
    o = J['old']
    s = ThresholdState(nclass=J['C'], m=J['stats_m'], min_group=min_group)
    s.mu_pos, s.var_pos, s.mu_neg, s.var_neg, s.t = o['mu_pos'], o['var_pos'], o['mu_neg'], o['var_neg'], o['t']
    return s


def _moments(J):
    per_gpu = []
    for kp, kn in zip(J['T1_T2']['kpos'], J['T1_T2']['kneg']):
        conf = torch.tensor(kp + kn + J['T1_T2']['ignored_255'], dtype=torch.float64)
        y = torch.tensor([1] * (len(kp) + len(kn)) + [255])
        yh = torch.tensor([1] * len(kp) + [0] * len(kn) + [1])
        per_gpu.append(group_moments(conf, yh, y))
    return per_gpu[0] + per_gpu[1]


def test_core_T2_T3_T4(J):
    mom = _moments(J)
    mp, vp = moments_to_stats(*mom[:3].tolist())
    mn, vn = moments_to_stats(*mom[3:].tolist())
    assert abs(mp - J['T1_T2']['mu_pos']) < 1e-6 and abs(vp - J['T1_T2']['var_pos']) < 1e-6
    assert abs(mn - J['T1_T2']['mu_neg']) < 1e-6 and abs(vn - J['T1_T2']['var_neg']) < 1e-6
    s = _old_state(J, J['min_group'])
    s.update(mom)
    for k in ('mu_pos', 'var_pos', 'mu_neg', 'var_neg'):
        assert abs(getattr(s, k) - J['T3'][k]) < 1e-6
    assert abs(s.t - J['T4']['t']) < 1e-9
    s10 = _old_state(J, 10)
    s10.update(mom)
    assert abs(s10.t - J['T1_T2']['t_if_min_group_10']) < 1e-9 and s10.n_skip_pos == s10.n_skip_neg == 1


def test_core_T4_real_and_A0(J):
    for v in J['T4']['real_C8'].values():
        r = tstar_stable(*moments_to_stats(*v['pos']), *moments_to_stats(*v['neg']), nclass=8)
        assert r['ok'] and abs(r['t'] - v['t']) < 1e-9
    a = J['T4']['A0']
    r = tstar_stable(a['mu_pos'], a['var'], a['mu_neg'], a['var'], nclass=a['C'])
    assert r['ok'] and abs(r['t'] - a['t']) < 1e-9
    assert not tstar_stable(0.5, 0.1, 0.5, 0.1)['ok']          # identical Gaussians: delta = 0


def test_core_T5(J):
    s = ThresholdState(nclass=8)
    traj = {}
    for i in range(1, 1001):
        s.update_from_stats(*J['T5']['batch'])
        traj[i] = s.t
    for k, v in J['T5']['t_by_iter'].items():
        assert abs(traj[int(k)] - v) < 1e-3


def test_core_T7_T13(J):
    k = torch.tensor(J['T6']['mix_k'], dtype=torch.float32)[None]
    y = torch.tensor(J['T6']['mix_y'])[None]
    pad = torch.zeros(1, 3, 3, dtype=torch.bool)
    pad[0, 2, 2] = True
    st = ThresholdState(nclass=3)
    st.t = J['T4']['t']
    m = (k >= 0.95).float()
    gt = torch.tensor(J['T13']['gt'])
    for name, rule, t in (('fixed_0.95', make_rule('fixed', 0.95, None), 0.95),
                          ('fixed_0.80', make_rule('fixed', 0.80, None), 0.80),
                          ('dawf', make_rule('dawf', 0.0, st), st.t)):
        w = apply_weight_fn(rule, y, k, m, {}, pad)
        assert w[0].int().tolist() == J['T7'][name]
        r = diag_metrics(k[0], y[0], gt, t, nclass=3)
        assert (r['n_conf_right'], r['n_zone1'], r['n_zone2'], r['n_zone3']) == (
            J['T13']['conf_right'], J['T13']['zone1'], J['T13']['zone2'], J['T13']['zone3'])
        assert abs(r['E1'] - J['T13']['E1'][name]) < 1e-6 and abs(r['E2'] - J['T13']['E2'][name]) < 1e-6
    assert torch.equal(apply_weight_fn(make_rule('fixed', 0.95, None), y, k, m, {}, pad), m.masked_fill(pad, 0))


def test_core_state_roundtrip():
    s = ThresholdState()
    s.update_from_stats(0.79, 0.03, 0.59, 0.025)
    s2 = ThresholdState().load_state_dict(s.state_dict())
    assert s2.state_dict() == s.state_dict()
