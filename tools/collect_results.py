"""Collect every final_eval.json under OUT_ROOT -> results_summary.csv, headroom deltas and comparison figures.

    python tools/collect_results.py [--out_root /kaggle/working/exp/oem_mt]

Writes <out_root>/summary/:
  results_summary.csv                       one row per finished run (split, oracle, iters, seed, mIoU S/T, seen/unseen,
                                            IoU per class of the student)
  headroom.json                             Δ1 = O1 - B, Δ2 = O2 - B, Δmax = O3 - B per (split, iters, seed), only
                                            between runs with the same split / split_seed / iters / seed (student, last iteration)
  compare_<split>_s<split_seed>_it<iters>_seed<seed>.png  student (solid) and teacher (dashed) mIoU curves of B / O1 / O2 / O3
  headroom_<split>_s<split_seed>_it<iters>_seed<seed>.png Δ1, Δ2, Δmax for overall / seen / unseen

Origin (PROVENANCE.md): file scan + CSV idea from Huan's own tools/collect_results.py (CCVC_Demo b44dc57);
rewritten for the mean-teacher outputs.
"""
import argparse
import csv
import json
import os
import sys

ORDER = ['none', 'o1', 'o2', 'o3']
LABEL = {'none': 'B', 'o1': 'O1', 'o2': 'O2', 'o3': 'O3'}
COLOR = {'none': '#444444', 'o1': '#d7263d', 'o2': '#2ea043', 'o3': '#7a3e9d'}


def find_runs(out_root):
    runs = []
    for dp, dns, fns in os.walk(out_root):
        dns[:] = [d for d in dns if d != 'trial' and '_old_' not in d and d != 'summary']
        if 'final_eval.json' in fns:
            with open(os.path.join(dp, 'final_eval.json'), encoding='utf-8') as f:
                fe = json.load(f)
            fe['run_dir'] = dp
            runs.append(fe)
    return runs


def _eval_rows(run_dir):
    p = os.path.join(run_dir, 'eval_log.csv')
    if not os.path.exists(p):
        return []
    with open(p, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def main():
    try:
        sys.stdout.reconfigure(encoding='utf-8')   # Δ on any console
    except (AttributeError, ValueError):
        pass
    p = argparse.ArgumentParser()
    p.add_argument('--out_root', default='/kaggle/working/exp/oem_mt')
    a = p.parse_args()
    runs = find_runs(a.out_root)
    out = os.path.join(a.out_root, 'summary')
    os.makedirs(out, exist_ok=True)
    if not runs:
        print('[collect] no finished run under %s' % a.out_root)
        return
    classes = list(runs[0].get('iou_student', {}).keys())
    fields = ['split', 'oracle', 'iters', 'seed', 'split_seed', 'n_labeled', 'n_unlabeled', 'n_val', 'miou_student',
              'miou_teacher', 'miou_student_seen', 'miou_student_unseen', 'miou_teacher_seen', 'miou_teacher_unseen',
              'n_val_seen', 'n_val_unseen', 'eval_mode', 'labeled_md5', 'val_md5', 'code_commit'] + \
             ['iou_student_%s' % c.replace(' ', '_') for c in classes] + ['run_dir']
    runs.sort(key=lambda r: (r['split'], int(r['iters']), int(r['seed']), ORDER.index(r['oracle'])
                             if r['oracle'] in ORDER else 99))
    with open(os.path.join(out, 'results_summary.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        for r in runs:
            row = dict(r)
            for c in classes:
                row['iou_student_%s' % c.replace(' ', '_')] = r['iou_student'].get(c)
            w.writerow(row)
    n_val = {r['n_val'] for r in runs}
    if len(n_val) > 1:
        print('[collect] WARNING: runs with different val sizes %s (dataset version changed?)' % sorted(n_val))

    groups = {}
    for r in runs:
        groups.setdefault((r['split'], int(r.get('split_seed') or 0), int(r['iters']), int(r['seed'])), {})[r['oracle']] = r
    headroom = []
    print('%-5s %-7s %-5s | %-28s | %s' % ('split', 'iters', 'seed', 'student mIoU B / O1 / O2 / O3',
                                          'Δ1 Δ2 Δmax (overall)'))
    for (split, sseed, iters, seed), g in sorted(groups.items()):
        rec = {'split': split, 'split_seed': sseed, 'iters': iters, 'seed': seed,
               'miou_student': {LABEL[o]: g[o]['miou_student'] for o in ORDER if o in g}}
        if 'none' in g:
            for key, o in (('delta1', 'o1'), ('delta2', 'o2'), ('delta_max', 'o3')):
                if o in g:
                    rec[key] = {part: g[o]['miou_student%s' % suf] - g['none']['miou_student%s' % suf]
                                for part, suf in (('overall', ''), ('seen', '_seen'), ('unseen', '_unseen'))}
        headroom.append(rec)
        vals = ' / '.join('%.2f' % g[o]['miou_student'] if o in g else '  -  ' for o in ORDER)
        ds = ' '.join('%+.2f' % rec[k]['overall'] if k in rec else '  -  ' for k in ('delta1', 'delta2', 'delta_max'))
        print('%-5s %-7d %-5d | %-28s | %s' % (split, iters, seed, vals, ds))
        try:
            plot_group(out, split, sseed, iters, seed, g, rec)
        except Exception as e:  # noqa: BLE001
            print('[collect] figure failed: %s: %s' % (type(e).__name__, e))
    with open(os.path.join(out, 'headroom.json'), 'w', encoding='utf-8') as f:
        json.dump(headroom, f, indent=2)
    print('[collect] %d run(s) -> %s' % (len(runs), out))


def plot_group(out, split, sseed, iters, seed, g, rec):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    tag = '%s_s%d_it%d_seed%d' % (split, sseed, iters, seed)

    fig, ax = plt.subplots(figsize=(9, 5))
    for o in ORDER:
        if o not in g:
            continue
        rows = _eval_rows(g[o]['run_dir'])
        x = [float(r['iter']) for r in rows]
        ax.plot(x, [float(r['miou_student']) for r in rows], 'o-', lw=2.2, color=COLOR[o],
                label='%s student (%.2f)' % (LABEL[o], g[o]['miou_student']))
        ax.plot(x, [float(r['miou_teacher']) for r in rows], '--', lw=1.0, color=COLOR[o], alpha=0.6,
                label='%s teacher' % LABEL[o])
    ax.set_xlabel('iteration')
    ax.set_ylabel('mIoU val (%)')
    ax.set_title('B vs oracle — split %s · it%d · seed %d (số chính: student, iter cuối)' % (split, iters, seed))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'compare_%s.png' % tag), dpi=90)
    plt.close(fig)

    keys = [k for k in ('delta1', 'delta2', 'delta_max') if k in rec]
    if not keys:
        return
    names = {'delta1': 'Δ1 = O1 − B\n(bỏ tự tin-sai)', 'delta2': 'Δ2 = O2 − B\n(thêm không tự tin-đúng)',
             'delta_max': 'Δmax = O3 − B\n(trọng tài hoàn hảo)'}
    parts = [('overall', '#444444'), ('seen', '#1f77e6'), ('unseen', '#d7263d')]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    xs = np.arange(len(keys))
    wbar = 0.26
    for j, (part, color) in enumerate(parts):
        vals = [rec[k][part] for k in keys]
        bars = ax.bar(xs + (j - 1) * wbar, vals, wbar, color=color, label=part)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, '%+.2f' % v, ha='center', va='bottom' if v >= 0 else 'top',
                    fontsize=8)
    ax.axhline(0, color='k', lw=0.8)
    ax.axhline(1.0, color='#7a3e9d', lw=0.8, ls=':', label='ngưỡng dừng sớm Δmax = 1')
    ax.set_xticks(xs)
    ax.set_xticklabels([names[k] for k in keys], fontsize=9)
    ax.set_ylabel('Δ mIoU student (điểm)')
    ax.set_title('Dư địa — split %s · it%d · seed %d' % (split, iters, seed))
    ax.grid(alpha=0.3, axis='y')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'headroom_%s.png' % tag), dpi=90)
    plt.close(fig)


if __name__ == '__main__':
    main()
