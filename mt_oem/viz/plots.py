"""Plots of one run rebuilt from its CSV logs (no training needed); called after every evaluation.

    python -m mt_oem.viz.plots <run_dir>       # writes <run_dir>/plots/*.png

miou_curve.png, seen_unseen_curve.png, per_class_iou.png (student | teacher), loss_curve.png, pseudo_stats.png,
conf4_curve.png

Origin (PROVENANCE.md): reading helpers, epoch axis, line colours and figure style come from Huan's own
tools/plot_run.py in CCVC_Demo (commit b44dc57); the plotted quantities are new (mean-teacher logs).
"""
import csv
import json
import os
import sys


def _rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float('nan')


def _line_color(rgb):
    # white/very light palette entries (Road) would vanish on a white background
    return (0.25, 0.25, 0.25) if sum(rgb) > 600 else tuple(c / 255.0 for c in rgb)


def plot_run(run_dir, quiet=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    cfg = {}
    if os.path.exists(os.path.join(run_dir, 'config.json')):
        with open(os.path.join(run_dir, 'config.json'), encoding='utf-8') as f:
            cfg = json.load(f)
    ipe = cfg.get('iters_per_epoch') or 0
    title = '%s · mt_%s · it%s · seed %s' % (cfg.get('split', '?'), cfg.get('oracle', '?'), cfg.get('iters', '?'),
                                              cfg.get('seed', '?'))
    out_dir = os.path.join(run_dir, 'plots')
    os.makedirs(out_dir, exist_ok=True)
    train = _rows(os.path.join(run_dir, 'train_log.csv'))
    evals = _rows(os.path.join(run_dir, 'eval_log.csv'))
    written = []

    def epoch_axis(ax):
        if ipe:
            sec = ax.secondary_xaxis('top', functions=(lambda x: x / ipe, lambda e: e * ipe))
            sec.set_xlabel('epoch')

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, name), dpi=90)
        plt.close(fig)
        written.append(name)

    if evals:
        x = [_f(r['iter']) for r in evals]
        # 1. mIoU student / teacher
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(x, [_f(r['miou_student']) for r in evals], 'o-', lw=2.8, color='C0', label='student (số chính)')
        ax.plot(x, [_f(r['miou_teacher']) for r in evals], 's--', lw=1.5, color='C1', label='teacher EMA')
        last = evals[-1]
        ax.annotate('%.2f' % _f(last['miou_student']), (x[-1], _f(last['miou_student'])), textcoords='offset points',
                    xytext=(5, 5), fontsize=9, color='C0')
        ax.set_xlabel('iteration')
        ax.set_ylabel('mIoU val (%)')
        ax.set_title('mIoU — ' + title)
        ax.grid(alpha=0.3)
        ax.legend()
        epoch_axis(ax)
        save(fig, 'miou_curve.png')

        # 2. seen / unseen cities
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ns, nu = evals[-1].get('n_val_seen'), evals[-1].get('n_val_unseen')
        ax.plot(x, [_f(r['miou_student_seen']) for r in evals], 'o-', lw=2.2, color='C0',
                label='student · seen (%s ảnh)' % ns)
        ax.plot(x, [_f(r['miou_student_unseen']) for r in evals], 'o--', lw=2.2, color='C3',
                label='student · unseen (%s ảnh)' % nu)
        ax.plot(x, [_f(r['miou_teacher_seen']) for r in evals], 's-', lw=1.0, color='C0', alpha=0.5,
                label='teacher · seen')
        ax.plot(x, [_f(r['miou_teacher_unseen']) for r in evals], 's--', lw=1.0, color='C3', alpha=0.5,
                label='teacher · unseen')
        ax.set_xlabel('iteration')
        ax.set_ylabel('mIoU val (%)')
        ax.set_title('Thành phố seen / unseen — ' + title)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        epoch_axis(ax)
        save(fig, 'seen_unseen_curve.png')

        # 3. per-class IoU, student | teacher
        cls = [k[len('iou_S_'):] for k in evals[0] if k.startswith('iou_S_')]
        palette = cfg.get('palette') or []
        fig, axes = plt.subplots(1, 2, figsize=(15, 5), sharey=True)
        for ax, (tag, name) in zip(axes, (('S', 'student'), ('T', 'teacher'))):
            for k, c in enumerate(cls):
                color = _line_color(palette[k]) if k < len(palette) else None
                ax.plot(x, [_f(r['iou_%s_%s' % (tag, c)]) for r in evals], 'o-', lw=1.5, color=color,
                        label=c.replace('_', ' '))
            ax.set_xlabel('iteration')
            ax.set_title('IoU từng lớp — %s' % name)
            ax.grid(alpha=0.3)
            epoch_axis(ax)
        axes[0].set_ylabel('IoU val (%)')
        axes[1].legend(fontsize=8, ncol=2)
        fig.suptitle(title)
        save(fig, 'per_class_iou.png')

        # 6. 4 zones of the teacher on val
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for key, color, lab in (('zone_conf_right', '#2ea043', 'tự tin – đúng'),
                                ('zone_conf_wrong', '#d7263d', 'tự tin – sai (bài toán 1)'),
                                ('zone_unconf_right', '#1f77e6', 'không tự tin – đúng (bài toán 2)'),
                                ('zone_unconf_wrong', '#f59120', 'không tự tin – sai')):
            ax.plot(x, [100 * _f(r[key]) for r in evals], 'o-', lw=1.8, color=color, label=lab)
        ax.set_xlabel('iteration')
        ax.set_ylabel('% pixel hợp lệ của val')
        ax.set_title('Teacher trên val: κ ≥ τ=%s × đúng/sai — %s' % (cfg.get('tau', '?'), title))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        epoch_axis(ax)
        save(fig, 'conf4_curve.png')

    if train:
        x = [_f(r['iter']) for r in train]
        # 4. losses
        keys = [('L_sup', 'L_sup'), ('L_u', 'L_u (chia |Ω|)'), ('lambda_u', 'λ_u'), ('L_total', 'L_sup + λ_u·L_u'),
                ('lr_head', 'lr (head; backbone = /10)')]
        fig, axes = plt.subplots(len(keys), 1, figsize=(8, 2.0 * len(keys)), sharex=True)
        for ax, (k, lab) in zip(axes, keys):
            ax.plot(x, [_f(r[k]) for r in train], lw=1.2)
            ax.set_ylabel(lab, fontsize=9)
            ax.grid(alpha=0.3)
        axes[0].set_title('Loss (trung bình mỗi %s iter) — %s' % (cfg.get('log_every', 50), title))
        axes[-1].set_xlabel('iteration')
        save(fig, 'loss_curve.png')

        # 5. pseudo-label statistics on the unlabeled batches
        oracle = any(r.get('frac_conf_wrong') not in (None, '') for r in train)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(x, [_f(r['frac_conf']) for r in train], lw=1.4, color='C0', label='frac_conf = mean(m_host)')
        ax.plot(x, [_f(r['w_mean']) for r in train], lw=1.4, color='C2', label='w_mean = mean(w)')
        ax.plot(x, [_f(r['kish']) for r in train], lw=1.2, color='C4', label='kish = (Σw)²/(Σw²·|Ω|)')
        if oracle:
            ax.plot(x, [_f(r['frac_conf_wrong']) for r in train], lw=1.2, color='#d7263d',
                    label='frac_conf_wrong (oracle)')
            ax.plot(x, [_f(r['frac_unconf_right']) for r in train], lw=1.2, color='#1f77e6',
                    label='frac_unconf_right (oracle)')
        ax.set_xlabel('iteration')
        ax.set_ylabel('tỉ lệ trên |Ω|')
        ax.set_ylim(-0.02, 1.02)
        ax.set_title('Nhãn giả trên ảnh không nhãn — ' + title)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        epoch_axis(ax)
        save(fig, 'pseudo_stats.png')

    if not quiet:
        print('plots written to %s: %s' % (out_dir, ', '.join(written) or 'nothing (no logs yet)'))
    return written


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit('usage: python -m mt_oem.viz.plots <run_dir>')
    plot_run(sys.argv[1])
