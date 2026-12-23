"""T11 - resume: dawf run of N iterations straight == the same run stopped at N/2 (last.pth) and resumed with the same
command: mu, var, t*, counters, every train_log column, final weights."""
import os

from conftest import RESUME_AT, T10_ITERS, finished, load_ckpt, read_csv, state_dicts_equal

SKIP = {'s_per_iter'}


def test_T11_stop_writes_dawf_state(train_runs):
    run = train_runs['D_resume']
    p1 = run['phases'][0]
    assert p1.code == 3, run['out']
    assert p1.status.get('iter') == RESUME_AT, p1.status


def test_T11_resume_equals_straight(train_runs):
    a = finished(train_runs['D_nodiag'])
    run = train_runs['D_resume']
    b = finished(run)
    log = open(os.path.join(b, 'log.txt'), encoding='utf-8', errors='replace').read()
    assert 'state restored at iter %d' % RESUME_AT in log, run['out']
    ra, rb = read_csv(os.path.join(a, 'train_log.csv')), read_csv(os.path.join(b, 'train_log.csv'))
    assert [r['iter'] for r in ra] == [str(i) for i in range(1, T10_ITERS + 1)]
    assert [r['iter'] for r in rb] == [r['iter'] for r in ra], [r['iter'] for r in rb]
    diffs = [(r1['iter'], c, r1[c], r2[c]) for r1, r2 in zip(ra, rb) for c in r1 if c not in SKIP and r1[c] != r2[c]]
    assert not diffs, 'resumed train_log differs (iter, column, straight, resumed): %s' % diffs[:20]
    # final ThresholdState (mu, var, t*, every counter) identical
    import json
    fa = json.load(open(os.path.join(a, 'final_eval.json'), encoding='utf-8'))['final_threshold_state']
    fb = json.load(open(os.path.join(b, 'final_eval.json'), encoding='utf-8'))['final_threshold_state']
    assert fa is not None and fa == fb, (fa, fb)
    assert fa['n_updates'] == T10_ITERS
    for fn in ('final.pth', 'teacher_%d.pth' % T10_ITERS):
        x, y = load_ckpt(os.path.join(a, fn)), load_ckpt(os.path.join(b, fn))
        bad = state_dicts_equal(x, y)
        assert not bad, '%s differs after resume: %s' % (fn, bad[:10])


def test_T11_threshold_state_roundtrip():
    from mt_dawf.threshold import ThresholdState
    s = ThresholdState()
    for _ in range(7):
        s.update_from_stats(0.79, 0.03, 0.59, 0.025)
    s.update_from_stats(0.125, 0.5, 0.125, 0.5)
    d = s.state_dict()
    s2 = ThresholdState(nclass=3, m=0.5, min_group=2).load_state_dict(d)
    assert s2.state_dict() == d
    s.update_from_stats(0.8, 0.02, 0.6, 0.03)
    s2.update_from_stats(0.8, 0.02, 0.6, 0.03)
    assert s2.state_dict() == s.state_dict()
