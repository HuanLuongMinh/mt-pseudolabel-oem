"""Tests of mt_dawf/viz.py and dawf_tools/collect_results_dawf.py on fake run dirs (CPU, no data, no torch model).

    python -m pytest -q tests_dawf/test_viz.py
"""
import csv
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from dawf_tools import collect_results_dawf as C  # noqa: E402
from mt_dawf import viz  # noqa: E402
from mt_oem.engine.metrics import miou  # noqa: E402

CLASSES = ['Bareland', 'Rangeland', 'Developed space', 'Road', 'Tree', 'Water', 'Agriculture land', 'Building']
CLS = [c.replace(' ', '_') for c in CLASSES]
PALETTE = [[128, 0, 0], [0, 255, 36], [148, 148, 148], [255, 255, 255], [34, 97, 38], [0, 69, 255],
           [75, 181, 73], [222, 31, 7]]
B_TRAIN = ['iter', 'epoch', 'lr_backbone', 'lr_head', 'L_sup', 'L_u', 'lambda_u', 'L_total', 'ema_a', 's_per_iter',
           'frac_conf', 'w_mean', 'kish', 'frac_conf_wrong', 'frac_unconf_right']
DAWF_TRAIN = ['thr_used', 't_star', 'mu_pos', 'var_pos', 'mu_neg', 'var_neg', 'n_pos', 'n_neg', 'n_delta_le0',
              'n_clamped', 'n_skip_pos', 'n_skip_neg', 't_outside_mu', 'n_omega', 'sum_m', 'sum_w']
B_EVAL = ['iter', 'epoch', 'eval_mode', 'eval_time_s', 'n_val', 'n_val_seen', 'n_val_unseen', 'miou_student',
          'miou_teacher', 'miou_student_seen', 'miou_student_unseen', 'miou_teacher_seen', 'miou_teacher_unseen',
          'zone_conf_right', 'zone_conf_wrong', 'zone_unconf_right', 'zone_unconf_wrong', 'pred_max_frac'] + \
         ['iou_S_%s' % c for c in CLS] + ['iou_T_%s' % c for c in CLS]
DIAG = ['iter', 'thr_used', 't_star', 'zone_conf_right', 'zone_unconf_right', 'zone_unconf_wrong', 'zone_conf_wrong',
        'E1_used', 'E2_used', 'E1_080', 'E2_080', 'E1_095', 'E2_095', 't_oracle', 'auroc_U', 'prec_used'] + \
       ['prec_used_%s' % c for c in CLS]
N_IMG = 20
NAMES = ['city%d_%d.tif' % (k % 5, k) for k in range(N_IMG)]


def _write_csv(path, fields, rows):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _fake_cms(seed, n=N_IMG, quality=0.6):
    rng = np.random.default_rng(seed)
    cms = rng.integers(0, 50, size=(n, 8, 8)).astype(np.int64)
    for k in range(8):
        cms[:, k, k] += (rng.integers(0, 400, size=n) * quality).astype(np.int64)
    return cms


def make_run(path, rule='dawf', main_offset=0.0, seed=1, shuffle=False, names=None, with_npz=True, iters_max=20000):
    """Fake run dir. eval_log student mIoU at 16k/18k/20k = 57.0, 58.0, 59.0 (+ main_offset)."""
    os.makedirs(os.path.join(path, 'per_image'), exist_ok=True)
    cfg = {'split': '1_8', 'oracle': 'none', 'iters': 20000, 'seed': 0, 'weight_rule': rule,
           'tau_rule': 0.80 if rule == 'fixed' else None, 'tau': 0.95, 'iters_per_epoch': 500, 'log_every': 50,
           'class_names': CLASSES, 'palette': PALETTE}
    with open(os.path.join(path, 'config.json'), 'w', encoding='utf-8') as f:
        json.dump(cfg, f)
    rng = np.random.default_rng(seed)
    # train_log: dense every 10 its up to 1000, then every 50
    its = list(range(10, 1001, 10)) + list(range(1050, iters_max + 1, 50))
    rows, t = [], 0.95
    for k, it in enumerate(its):
        mu_p = 0.70 + 0.2 * (1 - np.exp(-it / 3000))
        mu_n = 0.40 + 0.1 * (1 - np.exp(-it / 3000))
        t = 0.15 + 0.55 * (1 - np.exp(-it / 150)) + 0.01 * rng.standard_normal()
        lam = min(1.0, it / 504.0)
        r = {'iter': it, 'epoch': it / 500, 'lr_backbone': 1e-3, 'lr_head': 1e-2, 'L_sup': 0.5 / (1 + it / 2000),
             'L_u': 0.2, 'lambda_u': lam, 'L_total': 0.6, 'ema_a': 0.99, 's_per_iter': 0.5,
             'frac_conf': 0.5 + 0.3 * it / 20000, 'w_mean': 0.8, 'kish': 0.8, 'frac_conf_wrong': '',
             'frac_unconf_right': '',
             'thr_used': t if rule == 'dawf' else 0.80, 't_star': t, 'mu_pos': mu_p, 'var_pos': 0.02,
             'mu_neg': mu_n, 'var_neg': 0.05, 'n_pos': 1e6, 'n_neg': 2e5, 'n_delta_le0': k // 100,
             'n_clamped': 1 if it < 50 else 2, 'n_skip_pos': 0, 'n_skip_neg': k // 300,
             't_outside_mu': int(1500 < it < 3000), 'n_omega': 1e6, 'sum_m': 5e5, 'sum_w': 8e5}
        rows.append(r)
    _write_csv(os.path.join(path, 'train_log.csv'), B_TRAIN + DAWF_TRAIN, rows)
    # eval_log
    erows = []
    for it in range(2000, iters_max + 1, 2000):
        ms = {16000: 57.0, 18000: 58.0, 20000: 59.0}.get(it, 40 + it / 1000.0) + main_offset
        r = {'iter': it, 'epoch': it / 500, 'eval_mode': 'original', 'eval_time_s': 10, 'n_val': N_IMG,
             'n_val_seen': 12, 'n_val_unseen': 8, 'miou_student': ms, 'miou_teacher': ms + 0.5,
             'miou_student_seen': ms + 1, 'miou_student_unseen': ms - 1, 'miou_teacher_seen': ms + 1.5,
             'miou_teacher_unseen': ms - 0.5, 'zone_conf_right': 0.6, 'zone_conf_wrong': 0.05,
             'zone_unconf_right': 0.25, 'zone_unconf_wrong': 0.1, 'pred_max_frac': 0.3}
        for j, c in enumerate(CLS):
            r['iou_S_%s' % c] = ms + j - 3.5
            r['iou_T_%s' % c] = ms + j - 3.0
        erows.append(r)
        if with_npz and it in (16000, 18000, 20000):
            nm = list(names or NAMES)
            cms_s, cms_t = _fake_cms(seed * 100 + it, len(nm)), _fake_cms(seed * 100 + it + 1, len(nm))
            if shuffle:
                perm = np.random.default_rng(7).permutation(len(nm))
                nm, cms_s, cms_t = [nm[p] for p in perm], cms_s[perm], cms_t[perm]
            np.savez_compressed(os.path.join(path, 'per_image', 'eval_it%06d.npz' % it), names=np.array(nm),
                                cm_S=cms_s, cm_T=cms_t, zones_T=np.ones((len(nm), 4)),
                                zone_order=np.array(['conf_right', 'conf_wrong', 'unconf_right', 'unconf_wrong']),
                                iter=np.array(it), mode=np.array('original'), tau=np.array(0.95),
                                class_names=np.array(CLASSES))
    _write_csv(os.path.join(path, 'eval_log.csv'), B_EVAL, erows)
    # diag_log
    drows = []
    for it in list(range(500, iters_max + 1, 500)):
        r = {'iter': it, 'thr_used': 0.7 if rule == 'dawf' else 0.8, 't_star': 0.7, 'zone_conf_right': 0.6,
             'zone_unconf_right': 0.2 - it / 2e5, 'zone_unconf_wrong': 0.12, 'zone_conf_wrong': 0.08 + it / 2e5,
             'E1_used': 0.1, 'E2_used': 0.2, 'E1_080': 0.08, 'E2_080': 0.25, 'E1_095': 0.03, 'E2_095': 0.5,
             't_oracle': 0.75, 'auroc_U': 0.7, 'prec_used': 0.9}
        for j, c in enumerate(CLS):
            r['prec_used_%s' % c] = 0.8 + 0.02 * j
        drows.append(r)
    _write_csv(os.path.join(path, 'diag_log.csv'), DIAG, drows)
    with open(os.path.join(path, 'warnings.log'), 'w', encoding='utf-8') as f:
        f.write('it 1500: t* ngoài [mu-, mu+] 200 iter liên tiếp\n')
    if iters_max >= 20000:
        with open(os.path.join(path, 'final_eval.json'), 'w', encoding='utf-8') as f:
            json.dump({'miou_student': 59.0 + main_offset}, f)
    return path


@pytest.fixture
def three_runs(tmp_path):
    b = make_run(str(tmp_path / 'B'), rule='fixed', main_offset=0.0, seed=1)
    d = make_run(str(tmp_path / 'DAWF'), rule='dawf', main_offset=2.0, seed=2, shuffle=True)
    t = make_run(str(tmp_path / 'TAU080'), rule='fixed', main_offset=0.7, seed=3)
    return b, d, t, str(tmp_path / 'out')


# ---------------------------------------------------------------------------------------------------------------
def test_plot_dawf_run_outputs(tmp_path):
    run = make_run(str(tmp_path / 'r'))
    written = viz.plot_dawf_run(run, quiet=True)
    expect = {'tstar_trajectory.png', 'stats_mu_var.png', 'w_frac_lambda.png', 'counters.png', 'diag_zones.png',
              'diag_E1E2.png', 'diag_oracle_auroc_prec.png'}
    assert set(written) == expect
    for n in expect:
        assert os.path.getsize(os.path.join(run, 'plots_dawf', n)) > 5000
    # B's standard curves tolerate the extra columns
    assert os.path.exists(os.path.join(run, 'plots', 'miou_curve.png'))
    assert os.path.exists(os.path.join(run, 'plots', 'pseudo_stats.png'))


def test_plot_dawf_run_tolerates_missing(tmp_path):
    empty = str(tmp_path / 'empty')
    os.makedirs(empty)
    assert viz.plot_dawf_run(empty, quiet=True) == []
    # train_log with only B columns (no DAWF ones), no diag_log
    run = make_run(str(tmp_path / 'r'))
    os.remove(os.path.join(run, 'diag_log.csv'))
    rows = list(csv.DictReader(open(os.path.join(run, 'train_log.csv'), encoding='utf-8')))
    _write_csv(os.path.join(run, 'train_log.csv'), B_TRAIN, [{k: r[k] for k in B_TRAIN} for r in rows])
    written = viz.plot_dawf_run(run, quiet=True)
    assert 'tstar_trajectory.png' in written and not any(w.startswith('diag') for w in written)


def test_find_e_col_variants():
    for cols in (['E1_used', 'E1_080', 'E1_095'], ['E1@thr_used', 'E1@0.80', 'E1@0.95'],
                 ['e1_thr', 'E1_0.80', 'E1_0.95']):
        assert [viz.find_e_col(cols, 'E1', t) for t in ('used', '080', '095')] == cols
    assert viz.find_e_col(['E2_used'], 'E1', 'used') is None


def test_collect_all_outputs(three_runs):
    b, d, t, out = three_runs
    res = C.collect(b, d, t, out)
    for n in ('results_summary.csv', 'results_summary.md', 'compare_miou_curve.png', 'compare_per_class.png',
              'compare_tstar.png'):
        assert os.path.getsize(os.path.join(out, n)) > 200, n
    rows = list(csv.DictReader(open(os.path.join(out, 'results_summary.csv'), encoding='utf-8')))
    assert [r['row'] for r in rows] == ['B', 'DAWF', 'TAU080', 'DAWF-B', 'TAU080-B', 'DAWF-TAU080']
    assert rows[3]['ci95_main_lo'] and rows[3]['ci95_main_hi'] and rows[3]['n_val_images'] == str(N_IMG)
    md = open(os.path.join(out, 'results_summary.md'), encoding='utf-8').read()
    assert 'Một seed: mọi kết luận là thăm dò' in md
    # DAWF - B = +2.0 (clear), TAU080 - B = +0.7 (grey), DAWF - TAU080 = +1.3 (grey) -> row 0 "DAWF hơn B và TAU080"
    assert res['matched'] == [0]
    assert '| ▶ | **DAWF hơn B, và hơn TAU080**' in md
    assert res['diffs'][('DAWF', 'B')]['verdict_main'].startswith('khác biệt rõ')
    assert res['diffs'][('TAU080', 'B')]['verdict_main'].startswith('vùng xám')


def test_main_metric_is_mean_16_18_20(three_runs):
    b, d, t, out = three_runs
    res = C.collect(b, d, t, out, n_boot=0, figures=False)
    assert res['nums']['B']['main_S'] == pytest.approx(np.mean([57.0, 58.0, 59.0]))
    assert res['nums']['DAWF']['main_S'] == pytest.approx(60.0)
    assert res['nums']['DAWF']['sec_S'] == pytest.approx(61.0)
    assert res['nums']['DAWF']['main_T'] == pytest.approx(60.5)
    assert res['diffs'][('DAWF', 'B')]['main_S'] == pytest.approx(2.0)
    assert res['nums']['DAWF']['cls_main_Bareland'] == pytest.approx(60.0 - 3.5)


def test_bootstrap_deterministic_and_paired(three_runs):
    b, d, t, out = three_runs
    r1 = C.collect(b, d, t, out, figures=False)
    r2 = C.collect(b, d, t, out + '2', figures=False)
    for key in r1['ci']:
        assert r1['ci'][key] == r2['ci'][key]
    c = r1['ci'][('DAWF', 'B', 'main')]
    assert c['lo'] <= c['point'] <= c['hi'] and c['n_boot'] == 2000
    # point estimate from the npz = mean over checkpoints of mIoU(sum of per-image cm), names aligned
    pts = []
    for run in (d, b):
        v = []
        for it in (16000, 18000, 20000):
            z = np.load(os.path.join(run, 'per_image', 'eval_it%06d.npz' % it))
            v.append(miou(z['cm_S'].sum(0)))
        pts.append(np.mean(v))
    assert c['point'] == pytest.approx(pts[0] - pts[1])
    # the same resample indices for all pairs: CI(DAWF-B) - CI(TAU080-B) per resample equals DAWF-TAU080
    cnt = C.boot_counts(N_IMG)
    assert np.array_equal(cnt, C.boot_counts(N_IMG)) and cnt.sum(1).tolist() == [N_IMG] * 2000


def test_miou_batch_matches_b_metric():
    cms = _fake_cms(5)
    cms[0, 3, :] = 0
    cms[0, :, 3] = 0       # class absent -> left out, as in B
    assert C.miou_batch(cms[0]) == pytest.approx(miou(cms[0]))
    assert C.miou_batch(cms.sum(0)) == pytest.approx(miou(cms.sum(0)))


@pytest.mark.parametrize('delta,cls', [(0.5, 'xam'), (-0.5, 'xam'), (0.4999, 'khong'), (0.0, 'khong'),
                                       (1.8, 'xam'), (-1.8, 'xam'), (1.8001, 'ro'), (-2.5, 'ro'),
                                       (58.43 - 57.93, 'xam'), (59.73 - 57.93, 'xam'), (float('nan'), None)])
def test_verdict_boundaries(delta, cls):
    assert C.verdict_class(delta) == cls


def test_decision_rows():
    assert C.decision_matches(2.0, 0.3, 1.7) == [0]
    assert C.decision_matches(1.0, 1.2, -0.2) == [1]
    assert 2 in C.decision_matches(0.6, 1.5, -0.9)
    assert C.decision_matches(0.2, -0.3, 0.5) == [3]
    assert 4 in C.decision_matches(-1.0, -0.6, -0.4)
    assert C.decision_matches(1.0, float('nan'), 0.0) == []


def test_missing_tau080(three_runs, capsys):
    b, d, _, out = three_runs
    res = C.collect(b, d, os.path.join(out, 'does_not_exist'), out)
    printed = capsys.readouterr().out
    assert 'TAU080' in printed and 'thiếu' in printed
    rows = list(csv.DictReader(open(os.path.join(out, 'results_summary.csv'), encoding='utf-8')))
    assert rows[2]['row'] == 'TAU080' and rows[2]['source'] == 'thiếu'
    assert rows[4]['verdict_main'] == 'chưa đủ số liệu'
    assert res['ci'][('DAWF', 'B', 'main')] is not None and res['ci'][('TAU080', 'B', 'main')] is None
    assert res['matched'] == []
    for n in ('results_summary.md', 'compare_miou_curve.png', 'compare_per_class.png', 'compare_tstar.png'):
        assert os.path.exists(os.path.join(out, n))


def test_unfinished_run_and_b_reference(tmp_path):
    d = make_run(str(tmp_path / 'DAWF'), iters_max=12000)     # still running: no 16k..20k
    out = str(tmp_path / 'out')
    res = C.collect(None, d, None, out)
    assert res['nums']['B']['main_S'] == pytest.approx(57.93) and res['nums']['B']['sec_S'] == pytest.approx(58.40)
    assert np.isnan(res['nums']['DAWF']['main_S'])
    assert os.path.exists(os.path.join(out, 'results_summary.md'))


def test_names_mismatch_fails_loudly(tmp_path):
    b = make_run(str(tmp_path / 'B'), seed=1)
    other = ['x%d.tif' % k for k in range(N_IMG)]
    d = make_run(str(tmp_path / 'DAWF'), seed=2, names=other)
    with pytest.raises(SystemExit, match='không khớp'):
        C.collect(b, d, None, str(tmp_path / 'out'), figures=False)


def test_cli(three_runs):
    b, d, t, out = three_runs
    C.main(['--b_run', b, '--dawf_run', d, '--tau080_run', t, '--out', out, '--n_boot', '200'])
    assert os.path.exists(os.path.join(out, 'results_summary.csv'))


def test_npz_consistent_with_eval_log(three_runs):
    """When eval_log.csv comes from the same confusion matrices (as in a real run), no mismatch is flagged."""
    b, d, t, out = three_runs
    for run in (b, d):
        p = os.path.join(run, 'eval_log.csv')
        rows = list(csv.DictReader(open(p, encoding='utf-8')))
        for r in rows:
            it = int(r['iter'])
            if it in (16000, 18000, 20000):
                z = np.load(os.path.join(run, 'per_image', 'eval_it%06d.npz' % it))
                r['miou_student'] = repr(miou(z['cm_S'].sum(0)))
        _write_csv(p, B_EVAL, rows)
    res = C.collect(b, d, None, out, figures=False)
    c = res['ci'][('DAWF', 'B', 'main')]
    assert not c.get('mismatch') and c['point'] == pytest.approx(res['diffs'][('DAWF', 'B')]['main_S'], abs=1e-9)
    md = open(os.path.join(out, 'results_summary.md'), encoding='utf-8').read()
    assert 'Cảnh báo' not in md
