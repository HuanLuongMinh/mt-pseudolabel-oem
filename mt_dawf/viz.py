"""[new code] Figures of one DAWF / TAU080 run, rebuilt from its CSV logs (no training needed).

    python -m mt_dawf.viz <run_dir>        # writes <run_dir>/plots_dawf/*.png (+ B's <run_dir>/plots/*.png)

plots_dawf/
  tstar_trajectory.png   t* and thr_used vs iter with mu+/mu- (+-1 sigma bands); right panel = zoom on the first
                         1000 iterations with the expected warm-up curve of spec 4.1 ("mô phỏng (thống kê B@2k)")
  stats_mu_var.png       mu+, mu- and sigma^2+, sigma^2- over time
  w_frac_lambda.png      w_mean, frac_conf (left axis) and lambda_u (right axis)
  counters.png           n_delta_le0, n_clamped, n_skip_pos, n_skip_neg, t_outside_mu; n_pos / n_neg per window
  diag_zones.png         diag_log: 4 teacher zones on the probe (boundary 0.95), vùng 1 / vùng 2 highlighted
  diag_E1E2.png          diag_log: E1 (sai mà dùng) / E2 (đúng mà bỏ) at thr_used, 0.80, 0.95
  diag_oracle_auroc_prec.png  diag_log: t_oracle vs t* / thr_used, AUROC_U, precision of the used pixels (+ per class)

Column names follow DESIGN.md sections 5 and 6; every figure tolerates missing files / columns (it is skipped or the
missing curve is left out). Drawing must never stop training: plot_dawf_run catches everything per figure and the
training caller wraps the call in try/except as well.

Style (figure sizes, dpi 90, grid alpha 0.3, Vietnamese labels) follows mt_oem/viz/plots.py of B (read-only import).
"""
import json
import math
import os
import re
import sys

from mt_oem.viz.plots import _f, _rows

# spec 4.1: simulation with B's fixed statistics at 2k (T5); expected warm-up of t*, not a bug
WARMUP_REF = [(1, 0.150), (50, 0.367), (100, 0.501), (200, 0.631), (500, 0.699), (1000, 0.701)]
WARMUP_LABEL = 'mô phỏng (thống kê B@2k)'
ZONE_BOUNDARY = 0.95
OUT_SUBDIR = 'plots_dawf'


# ---------------------------------------------------------------------------------------------------------------
# reading helpers
# ---------------------------------------------------------------------------------------------------------------
def _col(rows, key):
    return [_f(r.get(key)) for r in rows]


def _has(rows, key):
    return any(math.isfinite(_f(r.get(key))) for r in rows)


def _norm(s):
    return re.sub(r'[^a-z0-9]', '', s.lower())


def find_e_col(cols, which, tag):
    """Locate the E1/E2 column of diag_log.csv for a threshold tag ('used' | '080' | '095').

    Canonical names (DESIGN 6): E1_used, E2_used, E1_080, E2_080, E1_095, E2_095; also accepts variants such as
    'E1@thr_used', 'E1_thr', 'E1_0.80', 'e1_t080'."""
    w = _norm(which)
    for c in cols:
        n = _norm(c)
        if not n.startswith(w):
            continue
        rest = n[len(w):]
        num80 = '080' in rest or rest.endswith('08')
        num95 = '095' in rest
        if tag == '080' and num80:
            return c
        if tag == '095' and num95:
            return c
        if tag == 'used' and not (num80 or num95) and any(p in rest for p in ('used', 'thr', 'cur')):
            return c
    return None


def _config(run_dir):
    p = os.path.join(run_dir, 'config.json')
    if os.path.exists(p):
        try:
            with open(p, encoding='utf-8') as f:
                return json.load(f)
        except (OSError, ValueError):
            return {}
    return {}


def run_title(cfg):
    rule = cfg.get('weight_rule', '?')
    tag = 'DAWF (t* thích nghi)' if rule == 'dawf' else ('cố định τ=%s' % cfg.get('tau_rule', cfg.get('tau', '?'))
                                                         if rule == 'fixed' else str(rule))
    return '%s · %s · it%s · seed %s' % (cfg.get('split', '?'), tag, cfg.get('iters', '?'), cfg.get('seed', '?'))


def _warn_count(run_dir):
    p = os.path.join(run_dir, 'warnings.log')
    if not os.path.exists(p):
        return None
    try:
        with open(p, encoding='utf-8', errors='replace') as f:
            return sum(1 for ln in f if ln.strip())
    except OSError:
        return None


# ---------------------------------------------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------------------------------------------
def _tstar_axes(ax, train, zoom):
    import numpy as np
    rows = [r for r in train if _f(r.get('iter')) <= 1000] if zoom else train
    if not rows:
        ax.text(0.5, 0.5, 'chưa có dòng nào ≤ 1000 iter', ha='center', va='center', transform=ax.transAxes)
        return
    x = np.array(_col(rows, 'iter'))
    for key, color, lab in (('mu_pos', '#2ea043', 'μ+ (teacher đúng)'), ('mu_neg', '#d7263d', 'μ− (teacher sai)')):
        if _has(rows, key):
            mu = np.array(_col(rows, key))
            ax.plot(x, mu, lw=1.0, color=color, alpha=0.9, label=lab)
            vk = 'var_' + key[3:]
            if _has(rows, vk):
                sd = np.sqrt(np.clip(np.array(_col(rows, vk)), 0, None))
                ax.fill_between(x, mu - sd, mu + sd, color=color, alpha=0.12, lw=0,
                                label='%s ± σ' % lab.split(' ')[0])
    if _has(rows, 't_star'):
        ax.plot(x, _col(rows, 't_star'), lw=2.0, color='C0', label='t* (tính được)')
    if _has(rows, 'thr_used'):
        ax.plot(x, _col(rows, 'thr_used'), lw=1.4, ls='--', color='k', label='thr_used (ngưỡng dùng)')
    if zoom:
        rx, ry = zip(*WARMUP_REF)
        ax.plot(rx, ry, 'D:', color='#7a3e9d', ms=5, lw=1.2, label=WARMUP_LABEL)
        ax.set_xlim(0, 1000)
    for v, lab in ((0.95, '0,95'), (0.80, '0,80')):
        ax.axhline(v, color='grey', lw=0.7, ls=':')
        ax.text(1.0, v, ' ' + lab, transform=ax.get_yaxis_transform(), fontsize=7, color='grey', va='center')
    ax.set_ylim(0, 1.05)
    ax.set_xlabel('iteration')
    ax.grid(alpha=0.3)


def fig_tstar(plt, train, title, nwarn):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={'width_ratios': [1.6, 1]})
    _tstar_axes(axes[0], train, zoom=False)
    _tstar_axes(axes[1], train, zoom=True)
    axes[0].set_ylabel('độ tự tin κ / ngưỡng')
    axes[0].set_title('Quỹ đạo t* — toàn bộ run')
    axes[1].set_title('Phóng to 1000 iter đầu (khởi động, spec §4.1)')
    h, lab = axes[1].get_legend_handles_labels()
    axes[1].legend(h, lab, fontsize=7, loc='lower right')
    sup = 't* và ngưỡng dùng — ' + title
    if nwarn is not None:
        sup += '   [warnings.log: %d dòng]' % nwarn
    fig.suptitle(sup, fontsize=11)
    return fig


def fig_mu_var(plt, train, title):
    x = _col(train, 'iter')
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True)
    for ax, keys, ylab in ((axes[0], (('mu_pos', '#2ea043', 'μ+ (teacher đúng)'), ('mu_neg', '#d7263d', 'μ− (teacher sai)')),
                            'trung bình κ (EMA)'),
                           (axes[1], (('var_pos', '#2ea043', 'σ²+'), ('var_neg', '#d7263d', 'σ²−')),
                            'phương sai κ (EMA)')):
        for k, c, lab in keys:
            if _has(train, k):
                ax.plot(x, _col(train, k), lw=1.5, color=c, label=lab)
        ax.set_ylabel(ylab)
        ax.grid(alpha=0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
    axes[1].set_xlabel('iteration')
    axes[0].set_title('Thống kê nhóm trên ảnh có nhãn (EMA) — ' + title)
    return fig


def fig_w_frac(plt, train, title):
    import numpy as np
    x = _col(train, 'iter')
    fig, ax = plt.subplots(figsize=(9, 4.5))
    if _has(train, 'w_mean'):
        w = _col(train, 'w_mean')
    elif _has(train, 'sum_w') and _has(train, 'n_omega'):
        w = list(np.array(_col(train, 'sum_w')) / np.maximum(np.array(_col(train, 'n_omega')), 1.0))
    else:
        w = None
    if w is not None:
        ax.plot(x, w, lw=1.6, color='C2', label='w_mean = mean(w) (pixel được dùng)')
    if _has(train, 'frac_conf'):
        ax.plot(x, _col(train, 'frac_conf'), lw=1.2, color='C0', label='frac_conf = mean(κ ≥ 0,95)')
    for v in (0.02, 0.98):
        ax.axhline(v, color='#d7263d', lw=0.6, ls=':')
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel('iteration')
    ax.set_ylabel('tỉ lệ trên |Ω|')
    ax.grid(alpha=0.3)
    h, lab = ax.get_legend_handles_labels()
    if _has(train, 'lambda_u'):
        ax2 = ax.twinx()
        ax2.plot(x, _col(train, 'lambda_u'), lw=1.0, color='#7a3e9d', ls='--', label='λ_u (trục phải)')
        ax2.set_ylabel('λ_u', color='#7a3e9d')
        ax2.set_ylim(bottom=0)
        h2, l2 = ax2.get_legend_handles_labels()
        h, lab = h + h2, lab + l2
    if h:
        ax.legend(h, lab, fontsize=8, loc='lower right')
    ax.set_title('Tỉ lệ pixel không nhãn được dùng — ' + title)
    return fig


def fig_counters(plt, train, title):
    import numpy as np
    x = np.array(_col(train, 'iter'))
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True)
    ax = axes[0]
    for k, c, lab in (('n_delta_le0', '#d7263d', 'n_delta_le0 (Δ ≤ 0, giữ t* cũ)'),
                      ('n_clamped', '#f59120', 'n_clamped (t* bị kẹp biên)'),
                      ('n_skip_pos', '#2ea043', 'n_skip_pos (nhóm + < MIN_GROUP)'),
                      ('n_skip_neg', '#1f77e6', 'n_skip_neg (nhóm − < MIN_GROUP)')):
        if _has(train, k):
            ax.step(x, _col(train, k), where='post', lw=1.5, color=c, label=lab)
    if _has(train, 't_outside_mu'):
        out = np.nan_to_num(np.array(_col(train, 't_outside_mu'))) > 0.5
        if out.any():
            ax.fill_between(x, 0, 1, where=out, transform=ax.get_xaxis_transform(), color='grey', alpha=0.15,
                            step='post', label='t* ngoài [μ−, μ+]')
    ax.set_ylabel('bộ đếm cộng dồn')
    ax.grid(alpha=0.3)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8)
    ax.set_title('Bộ đếm của t* — ' + title)
    ax = axes[1]
    for k, c, lab in (('n_pos', '#2ea043', 'n_pos (pixel teacher đúng / cửa sổ)'),
                      ('n_neg', '#d7263d', 'n_neg (pixel teacher sai / cửa sổ)')):
        if _has(train, k):
            v = np.array(_col(train, k), dtype=float)
            v[v <= 0] = np.nan
            ax.plot(x, v, lw=1.2, color=c, label=lab)
    if ax.get_legend_handles_labels()[0]:
        ax.set_yscale('log')
        ax.legend(fontsize=8)
    ax.set_ylabel('số pixel (log)')
    ax.set_xlabel('iteration')
    ax.grid(alpha=0.3)
    return fig


def fig_diag_zones(plt, diag, title):
    x = _col(diag, 'iter')
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for key, color, lab, lw in (('zone_conf_right', '#2ea043', 'tự tin – đúng', 1.2),
                                ('zone_conf_wrong', '#d7263d', 'vùng 3: tự tin – sai', 1.2),
                                ('zone_unconf_right', '#1f77e6', 'vùng 1: không tự tin mà đúng', 2.6),
                                ('zone_unconf_wrong', '#f59120', 'vùng 2: không tự tin và sai', 2.6)):
        if _has(diag, key):
            ax.plot(x, [100 * v for v in _col(diag, key)], 'o-', lw=lw, ms=4, color=color, label=lab)
    ax.set_xlabel('iteration')
    ax.set_ylabel('% pixel hợp lệ của probe')
    ax.set_title('Teacher trên probe (50 ảnh design): κ so với %s × đúng/sai — %s' % (
        str(ZONE_BOUNDARY).replace('.', ','), title), fontsize=10)
    ax.grid(alpha=0.3)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8)
    return fig


def fig_diag_e(plt, diag, title):
    cols = list(diag[0].keys()) if diag else []
    x = _col(diag, 'iter')
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), sharey=False)
    styles = {'used': ('-', 'o', 2.2, 'tại thr_used'), '080': ('--', 's', 1.4, 'tại 0,80'),
              '095': (':', '^', 1.4, 'tại 0,95')}
    for ax, which, color, name in ((axes[0], 'E1', '#d7263d', 'E1 = sai mà dùng'),
                                   (axes[1], 'E2', '#1f77e6', 'E2 = đúng mà bỏ')):
        for tag, (ls, mk, lw, lab) in styles.items():
            c = find_e_col(cols, which, tag)
            if c and _has(diag, c):
                ax.plot(x, _col(diag, c), ls=ls, marker=mk, ms=4, lw=lw, color=color, label='%s %s' % (which, lab))
        ax.set_xlabel('iteration')
        ax.set_ylabel(name)
        ax.set_title(name)
        ax.grid(alpha=0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
    fig.suptitle('E1 / E2 trên probe — ' + title, fontsize=11)
    return fig


def fig_diag_oracle(plt, diag, title, palette, class_names):
    x = _col(diag, 'iter')
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    ax = axes[0]
    for k, st, c, lab in (('t_oracle', 'o-', '#7a3e9d', 't*_oracle (biết GT probe)'),
                          ('t_star', 's--', 'C0', 't* (tính được)'),
                          ('thr_used', '^:', 'k', 'thr_used')):
        if _has(diag, k):
            ax.plot(x, _col(diag, k), st, ms=4, lw=1.6, color=c, label=lab)
    ax.set_ylim(0, 1.05)
    ax.set_title('t*_oracle so với t*')
    ax.set_xlabel('iteration')
    ax.set_ylabel('ngưỡng')
    ax.grid(alpha=0.3)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8)
    ax = axes[1]
    k = 'auroc_U' if _has(diag, 'auroc_U') else ('auroc_u' if _has(diag, 'auroc_u') else None)
    if k:
        ax.plot(x, _col(diag, k), 'o-', lw=1.8, color='#2ea043', label='AUROC (κ < 0,95)')
        ax.axhline(0.5, color='grey', lw=0.7, ls=':')
        ax.set_ylim(0.4, 1.0)
        ax.legend(fontsize=8)
    ax.set_title('AUROC_U: κ tách đúng/sai trong vùng κ < 0,95')
    ax.set_xlabel('iteration')
    ax.grid(alpha=0.3)
    ax = axes[2]
    pc = [c for c in (diag[0].keys() if diag else []) if c.startswith('prec_used_')]
    names = [c.replace(' ', '_') for c in (class_names or [])]
    for c in pc:
        cls = c[len('prec_used_'):]
        kidx = names.index(cls) if cls in names else -1
        color = None
        if 0 <= kidx < len(palette or []):
            rgb = palette[kidx]
            color = (0.25, 0.25, 0.25) if sum(rgb) > 600 else tuple(v / 255.0 for v in rgb)
        ax.plot(x, _col(diag, c), '-', lw=2.2 if cls == 'Bareland' else 0.9, color=color, alpha=0.8,
                label=cls.replace('_', ' '))
    if _has(diag, 'prec_used'):
        ax.plot(x, _col(diag, 'prec_used'), 'o-', lw=2.6, color='k', label='chung')
    ax.set_title('Precision của pixel được dùng (κ ≥ thr_used)')
    ax.set_xlabel('iteration')
    ax.grid(alpha=0.3)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=7, loc='center left', bbox_to_anchor=(1.01, 0.5))
    fig.suptitle('Chẩn đoán trên probe — ' + title, fontsize=11)
    return fig


# ---------------------------------------------------------------------------------------------------------------
def plot_dawf_run(run_dir, quiet=False, with_b=True):
    """Write <run_dir>/plots_dawf/*.png (and B's standard plots in <run_dir>/plots). Returns the list of names
    written. Never raises for bad / missing logs: each figure is independent and its error is printed."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    cfg = _config(run_dir)
    title = run_title(cfg)
    out_dir = os.path.join(run_dir, OUT_SUBDIR)
    os.makedirs(out_dir, exist_ok=True)
    train = _rows(os.path.join(run_dir, 'train_log.csv'))
    diag = _rows(os.path.join(run_dir, 'diag_log.csv'))
    written, errors = [], []
    pal = cfg.get('palette')
    cls_names = cfg.get('class_names')

    jobs = []
    if train:
        nwarn = _warn_count(run_dir)
        jobs += [('tstar_trajectory.png', lambda: fig_tstar(plt, train, title, nwarn)),
                 ('stats_mu_var.png', lambda: fig_mu_var(plt, train, title)),
                 ('w_frac_lambda.png', lambda: fig_w_frac(plt, train, title)),
                 ('counters.png', lambda: fig_counters(plt, train, title))]
    if diag:
        jobs += [('diag_zones.png', lambda: fig_diag_zones(plt, diag, title)),
                 ('diag_E1E2.png', lambda: fig_diag_e(plt, diag, title)),
                 ('diag_oracle_auroc_prec.png', lambda: fig_diag_oracle(plt, diag, title, pal, cls_names))]
    for name, make in jobs:
        fig = None
        try:
            fig = make()
            fig.tight_layout()
            fig.savefig(os.path.join(out_dir, name), dpi=90)
            written.append(name)
        except Exception as e:  # noqa: BLE001  (drawing must never stop training)
            errors.append('%s: %s: %s' % (name, type(e).__name__, e))
        finally:
            if fig is not None:
                plt.close(fig)
    if with_b:
        try:
            from mt_oem.viz.plots import plot_run
            plot_run(run_dir, quiet=True)
        except Exception as e:  # noqa: BLE001
            errors.append('B plot_run: %s: %s' % (type(e).__name__, e))
    if not quiet:
        print('[viz] %s: %s' % (out_dir, ', '.join(written) or 'nothing (no logs yet)'))
        for e in errors:
            print('[viz] WARNING figure failed: ' + e)
    return written


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit('usage: python -m mt_dawf.viz <run_dir>')
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except (AttributeError, ValueError):
        pass
    plot_dawf_run(sys.argv[1])
