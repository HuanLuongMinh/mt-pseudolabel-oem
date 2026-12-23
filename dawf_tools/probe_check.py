"""Step C of spec 7: DAWF trial of 300 iterations (ITERS=20000 lr schedule).

    python dawf_tools/probe_check.py --run <check dawf trial dir> [--iters 20000] [--n_runs 2] [--out report.json]

PASS needs: no NaN / Inf in L_sup, L_u, t_star; t* has the warm-up shape of spec 4.1 (falls from 0.95 to a low value,
then rises: min logged t* < 0.6, reached before the last row, and last t* > that min + MIN_RISE (default 0.05; the
dry run's 50-iteration mini check passes a smaller --min_rise); numbers need not match the table).
Prints s/iter (median of the trial, first 20 excluded, from trial_report.json), train VRAM per GPU, diag time, and
the projected hours for ITERS iterations: ITERS * s_iter + n_evals * eval_s + n_diags * diag_s (per run, x n_runs).
"""
import argparse
import csv
import json
import math
import os
import sys


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float('nan')


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def check(run, iters=20000, eval_every=2000, diag_every=500, n_runs=2, session_h=11.0, min_rise=0.05):
    tl = read_csv(os.path.join(run, 'train_log.csv'))
    dl = read_csv(os.path.join(run, 'diag_log.csv'))
    tr = {}
    p = os.path.join(run, 'trial_report.json')
    if os.path.exists(p):
        tr = json.load(open(p, encoding='utf-8'))
    probs = []
    if not tl:
        probs.append('train_log.csv empty or missing')
    nonfinite = [r['iter'] for r in tl if not all(math.isfinite(fnum(r.get(k))) for k in ('L_sup', 'L_u', 't_star'))]
    if nonfinite:
        probs.append('NaN/Inf (or missing t_star) at iters %s' % nonfinite[:10])
    ts = [(int(r['iter']), fnum(r['t_star'])) for r in tl if math.isfinite(fnum(r.get('t_star')))]
    shape = None
    if ts:
        last = ts[-1][1]
        jmin = min(range(len(ts)), key=lambda j: ts[j][1])       # first occurrence of the minimum
        tmin = ts[jmin][1]
        shape = {'first': ts[0], 'last': ts[-1], 'min': tmin, 'argmin_iter': ts[jmin][0],
                 'falls': tmin < 0.6, 'rises': jmin < len(ts) - 1 and last > tmin + min_rise, 'min_rise': min_rise}
        if not shape['falls']:
            probs.append('t* never falls below 0.6 (min logged t* %.4f at it %d)' % (tmin, ts[jmin][0]))
        if not shape['rises']:
            probs.append('t* does not rise by > %.3f after its minimum (min %.4f at it %d, last %.4f at it %d)' % (
                min_rise, tmin, ts[jmin][0], last, ts[-1][0]))
    s_it = tr.get('s_per_iter_median')
    eval_s = tr.get('eval_time_s') or 0.0
    diag_s = sum(fnum(r.get('time_s')) for r in dl) / len(dl) if dl else 0.0
    n_evals = len(set(range(eval_every, iters + 1, eval_every)) | {iters})
    n_diags = len(set(range(diag_every, iters + 1, diag_every)) | {iters}) if diag_every > 0 else 0
    hours = (iters * s_it + n_evals * eval_s + n_diags * diag_s) / 3600.0 if s_it else None
    mem = tr.get('memory_per_gpu') or []
    return {'ok': not probs, 'problems': probs, 'tstar_shape': shape, 'tstar_trajectory': ts,
            's_per_iter_median': s_it, 'eval_time_s': eval_s, 'diag_time_s': diag_s, 'n_evals': n_evals,
            'n_diags': n_diags, 'hours_per_run': hours, 'n_runs': n_runs,
            'hours_all_runs': hours * n_runs if hours else None,
            'sessions_all_runs': math.ceil(hours * n_runs / session_h) if hours else None,
            'memory_per_gpu': mem, 'run': os.path.abspath(run)}


def main():
    try:
        sys.stdout.reconfigure(encoding='utf-8')     # Vietnamese verdict on any console
    except AttributeError:
        pass
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    p.add_argument('--iters', type=int, default=20000)
    p.add_argument('--eval_every', type=int, default=2000)
    p.add_argument('--diag_every', type=int, default=500)
    p.add_argument('--n_runs', type=int, default=2)
    p.add_argument('--session_hours', type=float, default=11.0)
    p.add_argument('--min_rise', type=float, default=0.05)
    p.add_argument('--out', default='')
    a = p.parse_args()
    r = check(a.run, a.iters, a.eval_every, a.diag_every, a.n_runs, a.session_hours, a.min_rise)
    print('== Step C: DAWF trial ==')
    print('  t* trajectory (it: t*): ' + ', '.join('%d: %.4f' % (it, t) for it, t in r['tstar_trajectory']))
    if r['s_per_iter_median']:
        print('  %.3f s/iter | eval %.0f s | diag %.1f s | -> %.2f h / run, %d runs %.2f h (%d session(s) of %.1f h)' % (
            r['s_per_iter_median'], r['eval_time_s'], r['diag_time_s'], r['hours_per_run'], r['n_runs'],
            r['hours_all_runs'], r['sessions_all_runs'], a.session_hours))
    for k, m in enumerate(r['memory_per_gpu']):
        if m:
            print('  GPU%d train peak %.2f GB alloc / %.2f GB reserved' % (
                k, m.get('train_peak_allocated_gb', float('nan')), m.get('train_peak_reserved_gb', float('nan'))))
    for pr in r['problems']:
        print('  PROBLEM: ' + pr)
    print('KẾT QUẢ bước C: %s' % ('ĐẠT' if r['ok'] else 'TRƯỢT – dừng và báo Huan'))
    if a.out:
        with open(a.out, 'w', encoding='utf-8') as f:
            json.dump(r, f, indent=2, ensure_ascii=False)
    sys.exit(0 if r['ok'] else 1)


if __name__ == '__main__':
    main()
