"""T5 - start-up trajectory of t* (init mu = 1/8, var = 0.5, t = 0.95; constant batch statistics), tol 1e-3."""
from mt_dawf.threshold import ThresholdState

TOL5 = 1e-3


def test_T05_trajectory(J):
    T5 = J['T5']
    s = ThresholdState(nclass=T5['C'])            # defaults: m 0.99, init mu 1/nclass, var 0.5, t 0.95
    assert s.t == 0.95 and s.mu_pos == s.mu_neg == 1.0 / T5['C'] and s.var_pos == s.var_neg == 0.5
    want = {int(k): v for k, v in T5['t_by_iter'].items()}
    got = {}
    for i in range(1, max(want) + 1):
        s.update_from_stats(*T5['batch'])
        if i in want:
            got[i] = s.t
    bad = {i: (got[i], want[i]) for i in want if not abs(got[i] - want[i]) < TOL5}
    assert not bad, bad
    assert got[1] < 0.95 * 0.2              # the documented immediate drop 0.95 -> ~0.15


def test_T05_trajectory_through_moments(J):
    """Same trajectory fed as pooled moments (n large) through update(): the production path."""
    T5 = J['T5']
    mp, vp, mn, vn = T5['batch']
    n = 1000.0

    def mom(mu, var):
        return [n, n * mu, var * (n - 1) + n * mu * mu]
    s = ThresholdState(nclass=T5['C'])
    want = {int(k): v for k, v in T5['t_by_iter'].items()}
    for i in range(1, max(want) + 1):
        s.update(mom(mp, vp) + mom(mn, vn))
        if i in want:
            assert abs(s.t - want[i]) < TOL5, (i, s.t, want[i])
