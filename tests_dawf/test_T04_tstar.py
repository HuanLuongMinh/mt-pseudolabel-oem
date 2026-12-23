"""T4 - t* (stable root form, fp64, clamp [1/8, 1]): example, 4 real teacher-B statistics (C = 8), A ~ 0, Delta <= 0,
clamping counters."""
import math
import os
import re

import pytest

from conftest import EXAMPLE
from mt_dawf.threshold import ThresholdState, moments_to_stats, tstar_stable

TOL = 1e-6
TOL_REAL = 1e-9


def test_T04_example_t(J):
    T3 = J['T3']
    r = tstar_stable(T3['mu_pos'], T3['var_pos'], T3['mu_neg'], T3['var_neg'], nclass=J['C'])
    assert r['ok'] and not r['clamped']
    assert abs(r['t'] - J['T4']['t']) < TOL_REAL, r
    # the documented A, B, C, Delta of the example (rounded in the notes): sanity of the formula itself
    assert r['A'] > 0 and r['B'] > 0 and r['C'] < 0 and r['delta'] > 0


def test_T04_example_t_via_state_update(J):
    o = J['old']
    s = ThresholdState(nclass=J['C'], m=J['stats_m'], min_group=J['min_group'])
    s.mu_pos, s.var_pos, s.mu_neg, s.var_neg, s.t = o['mu_pos'], o['var_pos'], o['mu_neg'], o['var_neg'], o['t']
    e = J['T1_T2']
    kp = [k for g in e['kpos'] for k in g]
    kn = [k for g in e['kneg'] for k in g]
    s.update([len(kp), sum(kp), sum(k * k for k in kp), len(kn), sum(kn), sum(k * k for k in kn)])
    assert abs(s.t - J['T4']['t']) < TOL_REAL
    assert s.n_delta_le0 == 0 and s.n_clamped == 0


def _signs_from_notes():
    """Sign of A per checkpoint from the table of the notes ('| 2k | 0,70... | + |')."""
    txt = open(EXAMPLE, encoding='utf-8').read()
    out = {}
    for k, sign in re.findall(r'^\|\s*(\d+)k\s*\|\s*[0-9,]+\s*\|\s*([+−-])\s*\|', txt, re.M):
        out[str(int(k) * 1000)] = 1 if sign == '+' else -1
    return out


@pytest.mark.parametrize('ck', ['2000', '6000', '10000', '20000'])
def test_T04_real_teacher_B_stats(J, ck):
    v = J['T4']['real_C8'][ck]
    mp, vp = moments_to_stats(*v['pos'])
    mn, vn = moments_to_stats(*v['neg'])
    r = tstar_stable(mp, vp, mn, vn, nclass=8)
    assert r['ok'] and not r['clamped'], r
    assert abs(r['t'] - v['t']) < TOL_REAL, (ck, r['t'], v['t'])
    signs = _signs_from_notes()
    assert ck in signs, signs
    assert (r['A'] > 0) == (signs[ck] > 0), (ck, r['A'])
    # through ThresholdState as well (m = 0 -> state = batch stats)
    s = ThresholdState(nclass=8, m=0.0, min_group=10)
    s.update(list(v['pos']) + list(v['neg']))
    assert abs(s.t - v['t']) < TOL_REAL


def test_T04_A_exactly_zero_gives_midpoint(J):
    a = J['T4']['A0']
    r = tstar_stable(a['mu_pos'], a['var'], a['mu_neg'], a['var'], nclass=a['C'])
    assert r['ok'] and r['A'] == 0.0
    assert math.isfinite(r['t']) and abs(r['t'] - a['t']) < TOL_REAL, r
    assert abs(r['t'] - (a['mu_pos'] + a['mu_neg']) / 2) < TOL_REAL


@pytest.mark.parametrize('eps', [1e-14, -1e-14, 1e-12, -1e-12, 1e-10])
def test_T04_A_tiny_is_finite_and_near_midpoint(J, eps):
    a = J['T4']['A0']
    r = tstar_stable(a['mu_pos'], a['var'] + eps, a['mu_neg'], a['var'], nclass=a['C'])
    assert r['ok'], r
    assert abs(r['A']) > 0
    assert all(math.isfinite(r[k]) for k in ('t', 't_raw', 'A', 'B', 'C', 'delta'))
    assert abs(r['t'] - a['t']) < TOL, (eps, r['t'])


def test_T04_A_tiny_with_B_negative_is_finite():
    """mu+ < mu- and A ~ 0 -> B < 0 branch divides by 2A: result must still be finite (clamped), never NaN."""
    for eps in (1e-14, -1e-14):
        r = tstar_stable(0.65, 0.025 + eps, 0.85, 0.025, nclass=8)
        assert r['B'] < 0
        if r['ok']:
            assert math.isfinite(r['t']) and 1 / 8 <= r['t'] <= 1.0
        else:
            assert r['reason'] is not None


def test_T04_delta_le0_keeps_previous_t_and_counts():
    s = ThresholdState(nclass=8)          # mu+ = mu- = 1/8, var+ = var- = 0.5, t = 0.95
    s.t = 0.777
    info = s.update_from_stats(0.125, 0.5, 0.125, 0.5)   # identical Gaussians -> Delta = 0
    assert info['delta'] is not None and info['delta'] <= 0.0
    assert not info['ok'] and s.t == 0.777 and s.n_delta_le0 == 1 and s.n_clamped == 0
    s.update_from_stats(0.125, 0.5, 0.125, 0.5)
    assert s.t == 0.777 and s.n_delta_le0 == 2


def test_T04_delta_strictly_negative():
    # alpha != 1 moves C: equal means, different variances, large alpha -> no intersection
    r = tstar_stable(0.8, 0.01, 0.8, 0.02, nclass=8, alpha=10.0)
    if r['delta'] is not None and r['delta'] < 0:
        assert not r['ok'] and r['reason'] == 'delta<=0'
    r2 = tstar_stable(0.8, 0.01, 0.8, 0.02, nclass=8, alpha=0.01)
    found = [x for x in (r, r2) if x['delta'] is not None and x['delta'] < 0]
    assert found, 'no Delta < 0 case built (r %s, r2 %s)' % (r['delta'], r2['delta'])
    for x in found:
        assert not x['ok'] and x['t'] is None


@pytest.mark.parametrize('stats,bound', [
    ((1.05, 1e-3, 0.98, 1e-3), 1.0),            # equal variances -> midpoint 1.015 > 1
    ((0.12, 1e-3, 0.10, 1e-3), 1.0 / 8.0),       # midpoint 0.11 < 1/8
])
def test_T04_clamp_counts(stats, bound):
    r = tstar_stable(*stats, nclass=8)
    assert r['ok'] and r['clamped'], r
    assert (r['t_raw'] > 1.0) if bound == 1.0 else (r['t_raw'] < 1.0 / 8.0)
    s = ThresholdState(nclass=8, m=0.0)
    s.update_from_stats(*stats)
    assert s.t == bound and s.n_clamped == 1 and s.n_delta_le0 == 0
