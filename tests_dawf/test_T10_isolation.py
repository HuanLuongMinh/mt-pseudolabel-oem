"""T10 - isolation: (a) teacher weights and BN buffers unchanged by the labeled-crop forward (and the whole
dawf_step except the EMA, which is outside) and by the diagnostics probe; (b) weight_fn never receives GT;
(c) diagnostics on / off and shadow statistics on / off give identical training losses."""
import os
import random

import numpy as np
import pytest
import torch
import yaml

from _dawf_helpers import TinySeg
from conftest import REPO, T10_ITERS, finished, load_ckpt, read_csv, state_dicts_equal
from mt_dawf.labeled_stats import labeled_teacher_moments
from mt_dawf.losses import dawf_step
from mt_dawf.rules import DawfRule, FixedRule, make_rule
from mt_dawf.threshold import ThresholdState
from mt_oem.engine.dist import DistInfo
from mt_oem.engine.ema import make_teacher
from mt_oem.weighting.base import apply_weight_fn


def _teacher():
    torch.manual_seed(1)
    t = make_teacher(TinySeg(nclass=8))
    with torch.no_grad():                               # non-default BN statistics
        bn = t.backbone[1]
        bn.running_mean.uniform_(-1, 1)
        bn.running_var.uniform_(0.5, 2)
        bn.num_batches_tracked.fill_(7)
    return t


def _snap(m):
    return {k: v.detach().clone() for k, v in m.state_dict().items()}


def _same(a, b):
    return all(torch.equal(a[k], b[k]) for k in a)


def test_T10_teacher_unchanged_after_labeled_forward():
    t = _teacher()
    t.train()                                           # even if someone left it in train mode
    before = _snap(t)
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, 3, 16, 16, generator=g)
    y = torch.randint(0, 8, (2, 16, 16), generator=g)
    labeled_teacher_moments(t, x, y, amp=False)
    assert _same(before, _snap(t))
    assert all(p.grad is None for p in t.parameters())


def test_T10_teacher_unchanged_by_dawf_step():
    t, s = _teacher(), TinySeg(nclass=8)
    before = _snap(t)
    g = torch.Generator().manual_seed(0)
    bl = {'img': torch.randn(2, 3, 16, 16, generator=g), 'mask': torch.randint(0, 8, (2, 16, 16), generator=g)}
    bu = {'img_w': torch.randn(2, 3, 16, 16, generator=g), 'img_s': torch.randn(2, 3, 16, 16, generator=g),
          'pad': torch.zeros(2, 16, 16, dtype=torch.bool), 'cutmix': torch.zeros(2, 16, 16),
          'meta': {'id': ['a', 'b'], 'index': torch.arange(2)}}
    st = ThresholdState()
    ls, lu, aux, info = dawf_step(s, t, bl, bu, DawfRule(st), st, 0.95, False, torch.device('cpu'), DistInfo(),
                                  True)
    (ls + lu).backward()
    assert _same(before, _snap(t))
    assert info['moments'] is not None and st.n_updates == 1


def test_T10_teacher_and_rng_unchanged_after_diag_probe(dawf_fake, tmp_path):
    from mt_dawf.diag import run_diag
    from mt_dawf.probe_data import make_probe_loader
    cfg = yaml.safe_load(open(os.path.join(REPO, 'configs', 'oem.yaml'), encoding='utf-8'))
    t = _teacher()
    t.train()
    before = _snap(t)
    loader = make_probe_loader(dawf_fake.data, dawf_fake.probe)
    random.seed(5); np.random.seed(5); torch.manual_seed(5)
    r0 = (random.random(), np.random.rand(), torch.rand(1).item())
    random.seed(5); np.random.seed(5); torch.manual_seed(5)
    row = run_diag(t, loader, 4, 0.5, 0.5, torch.device('cpu'), False, cfg['nclass'], cfg['class_names'],
                   str(tmp_path / 'diag_log.csv'), mode='original', window=64)
    r1 = (random.random(), np.random.rand(), torch.rand(1).item())
    assert r0 == r1, 'run_diag changed the global RNG streams'
    assert _same(before, _snap(t))
    assert t.training is True                           # mode restored
    assert row['n_img'] == len([l for l in open(dawf_fake.probe, encoding='utf-8') if l.strip()])
    assert os.path.exists(str(tmp_path / 'diag_log.csv'))


def test_T10_weight_fn_never_receives_gt():
    y = torch.zeros(1, 2, 2, dtype=torch.long)
    k = torch.full((1, 2, 2), 0.9)
    pad = torch.zeros(1, 2, 2, dtype=torch.bool)
    gt = torch.zeros(1, 2, 2, dtype=torch.long)
    for rule in (FixedRule(0.8), DawfRule(ThresholdState()), make_rule('fixed', 0.95, None)):
        assert rule.needs_gt is False
        with pytest.raises(AssertionError):
            apply_weight_fn(rule, y, k, k, {}, pad, gt=gt)
        with pytest.raises(AssertionError):
            rule(y, k, k, {}, gt=gt)
        apply_weight_fn(rule, y, k, k, {}, pad)          # without GT: fine


def test_T10_train_builds_unlabeled_dataset_without_gt():
    import inspect
    import mt_dawf.train as T
    src = inspect.getsource(T.run)
    assert "need_gt=False" in src and 'assert not need_gt' in src


B_LOSS_COLS = ['iter', 'L_sup', 'L_u', 'lambda_u', 'L_total', 'ema_a', 'frac_conf', 'w_mean', 'kish', 'lr_backbone',
               'lr_head', 'n_omega', 'sum_m', 'sum_w', 'thr_used']


def test_T10_diag_on_off_same_losses(train_runs):
    a, b = finished(train_runs['D_nodiag']), finished(train_runs['D_diag'])
    ra, rb = read_csv(os.path.join(a, 'train_log.csv')), read_csv(os.path.join(b, 'train_log.csv'))
    assert len(ra) == len(rb) == T10_ITERS
    diffs = [(x['iter'], c, x[c], y[c]) for x, y in zip(ra, rb) for c in x if c != 's_per_iter' and x[c] != y[c]]
    assert not diffs, 'diag on/off changed train_log (iter, col, off, on): %s' % diffs[:20]
    d = read_csv(os.path.join(b, 'diag_log.csv'))
    assert [int(r['iter']) for r in d] == [4, 8, T10_ITERS], [r['iter'] for r in d]
    assert not os.path.exists(os.path.join(a, 'diag_log.csv'))
    for fn in ('final.pth', 'teacher_%d.pth' % T10_ITERS):
        bad = state_dicts_equal(load_ckpt(os.path.join(a, fn)), load_ckpt(os.path.join(b, fn)))
        assert not bad, '%s differs with diag on: %s' % (fn, bad[:10])


def test_T10_shadow_stats_on_off_same_losses(train_runs):
    s1, s0 = finished(train_runs['F_tau020_s1']), finished(train_runs['F_tau020_s0'])
    r1, r0 = read_csv(os.path.join(s1, 'train_log.csv')), read_csv(os.path.join(s0, 'train_log.csv'))
    assert len(r1) == len(r0) > 0
    diffs = [(x['iter'], c, x[c], y[c]) for x, y in zip(r1, r0) for c in B_LOSS_COLS if x[c] != y[c]]
    assert not diffs, 'shadow stats on/off changed losses (iter, col, on, off): %s' % diffs[:20]
    assert all(r['t_star'] != '' for r in r1) and all(r['t_star'] == '' for r in r0)
    for fn in ('final.pth',):
        bad = state_dicts_equal(load_ckpt(os.path.join(s1, fn)), load_ckpt(os.path.join(s0, fn)))
        assert not bad, '%s differs with shadow stats on: %s' % (fn, bad[:10])
