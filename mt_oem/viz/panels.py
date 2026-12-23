"""Panels drawn at every evaluation (rows = fixed val images, 2 seen + 2 unseen cities when possible).

eval_it<iter>.png : Image | Ground truth | Pred student | Lỗi student | Pred teacher | Lỗi teacher
conf4_it<iter>.png: Image | Ground truth | ŷ teacher | κ teacher | 4 vùng (tự tin/không tự tin × đúng/sai)

Origin (PROVENANCE.md): colorize / _shrink / layout and legend style come from Huan's own util/vis.py in CCVC_Demo
(commit b44dc57); the column set, error maps, 4-zone map, kappa heatmap and titles are new.
"""
import numpy as np
from PIL import Image

IGNORE_GT_COLOR = (0, 0, 0)               # ground truth 'unknown' (255)
RIGHT_COLOR = (235, 235, 235)             # error map: prediction = GT
WRONG_COLOR = (255, 0, 255)               # error map: prediction != GT
IGNORE_MAP_COLOR = (110, 110, 110)        # ignore pixels in error / zone maps
ZONE_COLORS = {                           # 4-zone map of the teacher (kappa vs tau, y_hat vs GT)
    'conf_right': (46, 160, 67),          # tự tin - đúng
    'conf_wrong': (215, 38, 61),          # tự tin - sai      (bài toán 1)
    'unconf_right': (31, 119, 230),       # không tự tin - đúng (bài toán 2)
    'unconf_wrong': (245, 145, 32),       # không tự tin - sai
}
ZONE_LABELS = {'conf_right': 'tự tin – đúng', 'conf_wrong': 'tự tin – sai (bài toán 1)',
               'unconf_right': 'không tự tin – đúng (bài toán 2)', 'unconf_wrong': 'không tự tin – sai'}
MAX_SIDE = 512                            # display resolution per cell


def colorize(label, palette):
    out = np.zeros(label.shape + (3,), dtype=np.uint8)
    out[:] = IGNORE_GT_COLOR
    for c, color in enumerate(palette):
        out[label == c] = color
    return out


def error_map(pred, gt):
    valid = gt != 255
    wrong = (pred != gt) & valid
    out = np.zeros(gt.shape + (3,), dtype=np.uint8)
    out[:] = RIGHT_COLOR
    out[wrong] = WRONG_COLOR
    out[~valid] = IGNORE_MAP_COLOR
    return out, wrong.sum() / max(valid.sum(), 1)


def zone_map(pred, conf, gt, tau):
    valid = gt != 255
    right = (pred == gt) & valid
    confident = conf >= tau
    zones = {'conf_right': confident & right, 'conf_wrong': confident & ~right & valid,
             'unconf_right': ~confident & right, 'unconf_wrong': ~confident & ~right & valid}
    out = np.zeros(gt.shape + (3,), dtype=np.uint8)
    out[:] = IGNORE_MAP_COLOR
    n = max(valid.sum(), 1)
    frac = {}
    for k, m in zones.items():
        out[m] = ZONE_COLORS[k]
        frac[k] = m.sum() / n
    return out, frac


def _shrink(arr, nearest):
    h, w = arr.shape[:2]
    scale = MAX_SIDE / max(h, w)
    if scale >= 1:
        return arr
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    if arr.dtype != np.uint8:
        return np.array(Image.fromarray(arr.astype(np.float32), mode='F').resize(size, Image.BILINEAR))
    return np.array(Image.fromarray(arr).resize(size, Image.NEAREST if nearest else Image.BILINEAR))


def _fmt(v):
    return 'n/a' if v is None or (isinstance(v, float) and np.isnan(v)) else '%.2f' % v


def _setup():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    return plt, Patch


def _class_handles(Patch, palette, names):
    return [Patch(facecolor=np.array(palette[c]) / 255.0, edgecolor='0.5', label=names[c]) for c in range(len(names))]


def save_eval_panel(res, cfg, head, path):
    samples = res.get('vis') or []
    if not samples:
        return
    plt, Patch = _setup()
    palette, names = cfg['palette'], cfg['class_names']
    cols = ['Image', 'Ground truth', 'Pred student (chính)', 'Lỗi student (ŷ ≠ GT)', 'Pred teacher (EMA)',
            'Lỗi teacher (ŷ ≠ GT)']
    n = len(samples)
    fig, axes = plt.subplots(n, 6, figsize=(20, 3.5 * n + 1.9), squeeze=False)
    for r, s in enumerate(samples):
        err_s, rs = error_map(s['pred_s'], s['gt'])
        err_t, rt = error_map(s['pred_t'], s['gt'])
        cells = [_shrink(s['image'], False), _shrink(colorize(s['gt'], palette), True),
                 _shrink(colorize(s['pred_s'], palette), True), _shrink(err_s, True),
                 _shrink(colorize(s['pred_t'], palette), True), _shrink(err_t, True)]
        for c, cell in enumerate(cells):
            ax = axes[r][c]
            ax.imshow(cell)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(cols[c], fontsize=11)
        axes[r][0].set_ylabel('%s\n%s [%s]\nmIoU S = %s · T = %s' % (
            s['name'], s['city'], s['group'], _fmt(s['miou_s']), _fmt(s['miou_t'])), fontsize=9)
        axes[r][3].set_xlabel('sai: %.1f%%' % (100.0 * rs), fontsize=10)
        axes[r][5].set_xlabel('sai: %.1f%%' % (100.0 * rt), fontsize=10)
    ni = res['n_images']
    title = ('%s | mIoU val (%d ảnh): student = %s (chính) · teacher = %s\n'
             'seen (%d ảnh) S/T = %s / %s · unseen (%d ảnh) S/T = %s / %s · eval %s' % (
                 head, ni['all'], _fmt(res['miou_S_all']), _fmt(res['miou_T_all']), ni['seen'],
                 _fmt(res['miou_S_seen']), _fmt(res['miou_T_seen']), ni['unseen'], _fmt(res['miou_S_unseen']),
                 _fmt(res['miou_T_unseen']), res['mode']))
    fig.suptitle(title, fontsize=12, fontweight='bold')
    handles = _class_handles(Patch, palette, names)
    handles += [Patch(facecolor=np.array(IGNORE_GT_COLOR) / 255.0, edgecolor='0.5', label='Ignore (unknown) – GT'),
                Patch(facecolor=np.array(RIGHT_COLOR) / 255.0, edgecolor='0.5', label='Đúng'),
                Patch(facecolor=np.array(WRONG_COLOR) / 255.0, edgecolor='0.5', label='Sai'),
                Patch(facecolor=np.array(IGNORE_MAP_COLOR) / 255.0, edgecolor='0.5', label='Ignore – map lỗi')]
    fig.legend(handles=handles, loc='lower center', ncol=6, fontsize=9, frameon=False)
    tot = 3.5 * n + 1.9
    fig.tight_layout(rect=(0, 1.3 / tot, 1, 1 - 0.8 / tot), h_pad=2.0)
    fig.savefig(path, dpi=80)
    plt.close(fig)


def save_conf4_panel(res, cfg, head, path):
    samples = res.get('vis') or []
    if not samples:
        return
    plt, Patch = _setup()
    palette, tau = cfg['palette'], res['tau']
    cols = ['Image', 'Ground truth', 'ŷ teacher', 'κ teacher (max softmax)', '4 vùng (κ ≥ τ = %.2f)' % tau]
    n = len(samples)
    fig, axes = plt.subplots(n, 5, figsize=(18, 3.5 * n + 1.9), squeeze=False)
    im = None
    for r, s in enumerate(samples):
        zmap, frac = zone_map(s['pred_t'], s['conf_t'], s['gt'], tau)
        cells = [_shrink(s['image'], False), _shrink(colorize(s['gt'], palette), True),
                 _shrink(colorize(s['pred_t'], palette), True), None, _shrink(zmap, True)]
        for c, cell in enumerate(cells):
            ax = axes[r][c]
            if c == 3:
                im = ax.imshow(_shrink(s['conf_t'].astype(np.float32), False), cmap='viridis', vmin=0.0, vmax=1.0)
            else:
                ax.imshow(cell)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(cols[c], fontsize=11)
        axes[r][0].set_ylabel('%s\n%s [%s]\nmIoU T = %s' % (s['name'], s['city'], s['group'], _fmt(s['miou_t'])),
                              fontsize=9)
        axes[r][3].set_xlabel('κ ≥ τ: %.1f%%' % (100.0 * float((s['conf_t'] >= tau)[s['gt'] != 255].mean())
                                                if (s['gt'] != 255).any() else 0.0), fontsize=9)
        axes[r][4].set_xlabel('TĐ %.1f · TS %.1f · KĐ %.1f · KS %.1f (%%)' % tuple(
            100.0 * frac[k] for k in ('conf_right', 'conf_wrong', 'unconf_right', 'unconf_wrong')), fontsize=9)
    tot = 3.5 * n + 1.9
    bottom, top = 1.3 / tot, 1 - 0.8 / tot
    fig.subplots_adjust(left=0.05, right=0.92, top=top, bottom=bottom, wspace=0.05, hspace=0.25)
    if im is not None:
        cax = fig.add_axes([0.935, bottom + 0.05 * (top - bottom), 0.012, 0.9 * (top - bottom)])
        cb = fig.colorbar(im, cax=cax)
        cb.set_label('κ teacher')
        cb.ax.axhline(tau, color='red', lw=2)
        cb.ax.text(1.8, tau, 'τ', color='red', va='center', fontsize=11, transform=cb.ax.get_yaxis_transform())
    z = res['zones']
    title = ('%s | teacher trên toàn val (pixel hợp lệ): tự tin–đúng %.1f%% · tự tin–sai %.1f%% · '
             'không tự tin–đúng %.1f%% · không tự tin–sai %.1f%%' % (
                 head, 100 * z['conf_right'], 100 * z['conf_wrong'], 100 * z['unconf_right'],
                 100 * z['unconf_wrong']))
    fig.suptitle(title, fontsize=11.5, fontweight='bold')
    handles = _class_handles(Patch, palette, cfg['class_names'])
    handles += [Patch(facecolor=np.array(ZONE_COLORS[k]) / 255.0, edgecolor='0.5', label=ZONE_LABELS[k])
                for k in ('conf_right', 'conf_wrong', 'unconf_right', 'unconf_wrong')]
    handles += [Patch(facecolor=np.array(IGNORE_MAP_COLOR) / 255.0, edgecolor='0.5', label='Ignore')]
    fig.legend(handles=handles, loc='lower center', ncol=7, fontsize=9, frameon=False)
    fig.savefig(path, dpi=80)
    plt.close(fig)
