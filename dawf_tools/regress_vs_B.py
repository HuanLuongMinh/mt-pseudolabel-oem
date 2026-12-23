"""Step B of spec 7: fixed TAU=0.95, 300 iterations (ITERS=20000 lr schedule) vs B's train_log.csv at 50, 100, ..., 300.

    python dawf_tools/regress_vs_B.py --ours <check run dir> --b_run <B run dir> [--out report.json]

Our run logs every 10 iterations (it <= 1000) with raw window sums; rows are merged into B's 50-iteration windows
exactly: L_sup / L_u = mean of the per-iteration losses (each 10-row is a mean over n_win iterations ->
weighted by n_win), frac_conf = sum(sum_m) / sum(n_omega), w_mean = sum(sum_w) / sum(n_omega).
FAIL (exit 1) if at >= 2 checkpoints: |L_sup ours / L_sup B - 1| > 10 %, or |frac_conf ours - B| > 0.02.
Also prints torch / CUDA of both runs (B: config.json; GPUs are not deterministic, exact equality is not expected).
"""
import argparse
import csv
import json
import os
import sys

CHECKPOINTS = (50, 100, 150, 200, 250, 300)
REL_LSUP = 0.10
ABS_FRAC = 0.02


def rows(path):
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float('nan')


def merge_windows(our_rows, checkpoints, width=50):
    """our rows (iter, n_win, L_sup, L_u, n_omega, sum_m, sum_w) -> {k: merged values over iterations (k-width, k]}."""
    out = {}
    for k in checkpoints:
        sel = [r for r in our_rows if k - width < int(r['iter']) <= k]
        n = sum(int(x) for x in (fnum(r.get('n_win')) for r in sel) if x == x)
        covered = n == width and sel and int(sel[-1]['iter']) == k
        if not covered:
            out[k] = None
            continue
        nw = [fnum(r['n_win']) for r in sel]
        om = sum(fnum(r['n_omega']) for r in sel)
        out[k] = {
            'L_sup': sum(w * fnum(r['L_sup']) for w, r in zip(nw, sel)) / n,
            'L_u': sum(w * fnum(r['L_u']) for w, r in zip(nw, sel)) / n,
            'frac_conf': sum(fnum(r['sum_m']) for r in sel) / om if om > 0 else float('nan'),
            'w_mean': sum(fnum(r['sum_w']) for r in sel) / om if om > 0 else float('nan'),
            'n_rows': len(sel)}
    return out


def compare(ours, b_rows, checkpoints=CHECKPOINTS):
    bmap = {int(r['iter']): r for r in b_rows}
    table, n_bad = [], 0
    for k in checkpoints:
        o, b = ours.get(k), bmap.get(k)
        if o is None or b is None:
            table.append({'iter': k, 'missing': 'ours' if o is None else 'B'})
            n_bad += 1
            continue
        lb, fb = fnum(b['L_sup']), fnum(b['frac_conf'])
        rel = abs(o['L_sup'] / lb - 1.0) if lb else float('inf')
        dfr = abs(o['frac_conf'] - fb)
        bad = (not rel <= REL_LSUP) or (not dfr <= ABS_FRAC)
        n_bad += int(bad)
        table.append({'iter': k, 'L_sup_ours': o['L_sup'], 'L_sup_B': lb, 'L_sup_rel_diff': rel,
                      'frac_conf_ours': o['frac_conf'], 'frac_conf_B': fb, 'frac_conf_abs_diff': dfr,
                      'L_u_ours': o['L_u'], 'L_u_B': fnum(b['L_u']), 'w_mean_ours': o['w_mean'],
                      'w_mean_B': fnum(b['w_mean']), 'flag': bad})
    return table, n_bad


def main():
    try:
        sys.stdout.reconfigure(encoding='utf-8')     # Vietnamese verdict on any console
    except AttributeError:
        pass
    p = argparse.ArgumentParser()
    p.add_argument('--ours', required=True, help='our run dir (train_log.csv, config.json)')
    p.add_argument('--b_run', required=True, help="B's run dir (train_log.csv, config.json)")
    p.add_argument('--out', default='')
    p.add_argument('--checkpoints', default=','.join(str(c) for c in CHECKPOINTS))
    a = p.parse_args()
    cps = tuple(int(x) for x in a.checkpoints.split(','))
    our_rows = rows(os.path.join(a.ours, 'train_log.csv'))
    b_rows = rows(os.path.join(a.b_run, 'train_log.csv'))
    ours = merge_windows(our_rows, cps)
    table, n_bad = compare(ours, b_rows, cps)

    def cfg(d):
        try:
            return json.load(open(os.path.join(d, 'config.json'), encoding='utf-8'))
        except (OSError, ValueError):
            return {}
    co, cb = cfg(a.ours), cfg(a.b_run)
    env = {k: {'ours': co.get(k), 'B': cb.get(k)} for k in ('torch', 'cuda', 'gpus', 'world_size', 'amp', 'iters',
                                                             'batch_size', 'crop_size', 'tau', 'labeled_md5',
                                                             'unlabeled_md5', 'val_md5', 'iters_per_epoch')}
    ok = n_bad < 2
    print('== Step B: fixed TAU=0.95 vs B (train_log.csv, windows of 50 iterations) ==')
    print('%6s %10s %10s %8s | %9s %9s %7s | %s' % ('iter', 'L_sup', 'L_sup B', 'rel', 'frac_conf', 'frac B',
                                                     'diff', 'flag'))
    for r in table:
        if 'missing' in r:
            print('%6d  missing (%s)' % (r['iter'], r['missing']))
            continue
        print('%6d %10.4f %10.4f %7.1f%% | %9.4f %9.4f %7.4f | %s' % (
            r['iter'], r['L_sup_ours'], r['L_sup_B'], 100 * r['L_sup_rel_diff'], r['frac_conf_ours'],
            r['frac_conf_B'], r['frac_conf_abs_diff'], 'LỆCH' if r['flag'] else 'ok'))
    for k, v in env.items():
        mark = '' if v['ours'] == v['B'] else '   <- khác'
        print('  %-16s ours=%s | B=%s%s' % (k, v['ours'], v['B'], mark))
    print('KẾT QUẢ bước B: %s (%d mốc lệch; ngưỡng: >= 2 mốc với L_sup lệch > 10%% hoặc frac_conf lệch > 0.02)' % (
        'ĐẠT' if ok else 'TRƯỢT – dừng và báo Huan', n_bad))
    rep = {'ok': ok, 'n_flagged': n_bad, 'table': table, 'env': env, 'rel_lsup': REL_LSUP, 'abs_frac': ABS_FRAC,
           'ours': os.path.abspath(a.ours), 'b_run': os.path.abspath(a.b_run)}
    if a.out:
        with open(a.out, 'w', encoding='utf-8') as f:
            json.dump(rep, f, indent=2, ensure_ascii=False)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
