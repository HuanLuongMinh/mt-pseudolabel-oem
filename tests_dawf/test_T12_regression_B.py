"""T12 - regression vs B: mt_dawf.train with WEIGHT_RULE=fixed, TAU=0.95 gives EXACTLY the losses of B's original
mt_oem.engine.train (vendored = commit 7772bdbd) on CPU fake data, 20 steps, train_log every iteration; plus the final
student / teacher weights bit for bit. A second pair at tau = 0.2 (host tau = rule tau) exercises a non-zero L_u."""
import os

import pytest

from conftest import REPO, T12_ITERS, finished, load_ckpt, read_csv, state_dicts_equal

B_COLS = ['iter', 'epoch', 'lr_backbone', 'lr_head', 'L_sup', 'L_u', 'lambda_u', 'L_total', 'ema_a', 'frac_conf',
          'w_mean', 'kish', 'frac_conf_wrong', 'frac_unconf_right']          # every B column except s_per_iter


def test_T12_vendored_B_is_commit_7772bdbd():
    import json
    m = json.load(open(os.path.join(REPO, 'B_VENDOR_MANIFEST.json'), encoding='utf-8'))
    assert m['commit'].startswith('7772bdbd')
    assert open(os.path.join(REPO, 'CODE_COMMIT_B')).read().strip().startswith('7772bdbd')


@pytest.mark.parametrize('pair', [('B_tau095', 'F_tau095_s1'), ('B_tau020', 'F_tau020_s1')])
def test_T12_fixed_equals_B(train_runs, pair):
    b, f = (finished(train_runs[p]) for p in pair)
    rb, rf = read_csv(os.path.join(b, 'train_log.csv')), read_csv(os.path.join(f, 'train_log.csv'))
    assert len(rb) == T12_ITERS and [int(r['iter']) for r in rb] == list(range(1, T12_ITERS + 1))
    assert [int(r['iter']) for r in rf] == [int(r['iter']) for r in rb]
    diffs = [(r1['iter'], c, r1[c], r2[c]) for r1, r2 in zip(rb, rf) for c in B_COLS if r1[c] != r2[c]]
    assert not diffs, 'train_log differs from B (iter, column, B, ours): %s' % diffs[:20]
    # w == m_host for the fixed rule with host tau = rule tau
    assert all(r['w_mean'] == r['frac_conf'] for r in rf)
    # weights bit for bit
    for fn in ('final.pth', 'teacher_%d.pth' % T12_ITERS):
        a, c = load_ckpt(os.path.join(b, fn)), load_ckpt(os.path.join(f, fn))
        a = a.get('student', a.get('model', a)) if isinstance(a, dict) and 'student' in a else a
        c = c.get('student', c.get('model', c)) if isinstance(c, dict) and 'student' in c else c
        bad = state_dicts_equal(a, c)
        assert not bad, '%s differs from B: %s' % (fn, bad[:10])


def test_T12_low_tau_pair_is_not_trivial(train_runs):
    """Sanity of the tau = 0.2 pair: some pixels used and some not, L_u > 0 (otherwise the comparison is weak)."""
    rows = read_csv(os.path.join(finished(train_runs['B_tau020']), 'train_log.csv'))
    fc = [float(r['frac_conf']) for r in rows]
    assert any(0.0 < x < 1.0 for x in fc), fc
    assert any(float(r['L_u']) > 0 for r in rows)
