"""T3 - EMA of mu and of the VARIANCE (not the std), m = 0.99, per group."""
import math

from mt_dawf.threshold import ThresholdState

TOL = 1e-6


def _old_state(J):
    o = J['old']
    s = ThresholdState(nclass=J['C'], m=J['stats_m'], min_group=J['min_group'])
    s.mu_pos, s.var_pos, s.mu_neg, s.var_neg, s.t = o['mu_pos'], o['var_pos'], o['mu_neg'], o['var_neg'], o['t']
    return s


def _example_moments(J):
    e = J['T1_T2']
    kp = [k for g in e['kpos'] for k in g]
    kn = [k for g in e['kneg'] for k in g]
    return [len(kp), sum(kp), sum(k * k for k in kp), len(kn), sum(kn), sum(k * k for k in kn)]


def test_T03_ema_example(J):
    s = _old_state(J)
    s.update(_example_moments(J))
    for k in ('mu_pos', 'var_pos', 'mu_neg', 'var_neg'):
        assert abs(getattr(s, k) - J['T3'][k]) < TOL, (k, getattr(s, k), J['T3'][k])
    assert s.n_updates == 1 and s.n_skip_pos == 0 and s.n_skip_neg == 0


def test_T03_ema_is_on_variance_not_std():
    """Large variance gap so the two EMAs differ by >> 1e-6: var 0.5 -> batch var 0.0327."""
    s = ThresholdState(nclass=8, m=0.99, min_group=2)
    s.update_from_stats(0.7911, 0.0327, 0.5881, 0.0250)
    exp_var = 0.99 * 0.5 + 0.01 * 0.0327
    std_route = (0.99 * math.sqrt(0.5) + 0.01 * math.sqrt(0.0327)) ** 2
    assert abs(s.var_pos - exp_var) < 1e-12
    assert abs(s.var_pos - std_route) > 1e-3
    assert abs(s.mu_pos - (0.99 * 0.125 + 0.01 * 0.7911)) < 1e-12
    assert abs(s.var_neg - (0.99 * 0.5 + 0.01 * 0.0250)) < 1e-12


def test_T03_groups_are_independent(J):
    """Only the wrong group below min_group -> only the right group moves."""
    s = _old_state(J)
    s.min_group = 4                      # n+ = 6 >= 4, n- = 3 < 4
    s.update(_example_moments(J))
    o = J['old']
    assert abs(s.mu_pos - J['T3']['mu_pos']) < TOL and abs(s.var_pos - J['T3']['var_pos']) < TOL
    assert s.mu_neg == o['mu_neg'] and s.var_neg == o['var_neg'] and s.n_skip_neg == 1 and s.n_skip_pos == 0
