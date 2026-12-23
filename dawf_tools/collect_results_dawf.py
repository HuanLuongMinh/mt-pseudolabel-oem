"""[new code] Compare B / DAWF / TAU080 (spec section 9): main numbers, verdicts, paired bootstrap CI, figures.

    python dawf_tools/collect_results_dawf.py --b_run <B run dir> --dawf_run <dir> --tau080_run <dir> --out <dir>

Any of the three runs may be missing (not given, directory absent, or not finished yet): what is missing is printed and
the rest is still written. Without a B run dir the reference numbers of spec 9 are used for B (main 57.93,
20k 58.40; no curves, no per-class IoU, no CI against B).

Main number  = mean STUDENT mIoU at 16k, 18k, 20k (eval_log.csv); secondary = student mIoU at 20k; teacher likewise.
Verdict on |Δ| (spec 9): > 1.8 khác biệt rõ | 0.5 .. 1.8 vùng xám (cần thêm seed) | < 0.5 không khác.
Paired bootstrap 95% CI over the val images (per_image/eval_it{016000,018000,020000}.npz, key cm_S / cm_T):
2000 resamples, numpy default_rng(0), the SAME resampled image indices for the 3 checkpoints and both runs; the
mIoU of a resample sums the confusion matrices of its images (same rule as eval_log.csv / tools/group_miou.py).
The CI only reflects the choice of val images, not seed-to-seed variation: one seed -> every conclusion is exploratory.

Writes in --out: results_summary.csv, results_summary.md, compare_miou_curve.png, compare_per_class.png,
compare_tstar.png.
"""
import argparse
import csv
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

MAIN_ITERS = (16000, 18000, 20000)
SEC_ITER = 20000
B_REF_MAIN, B_REF_20K, O2_REF_MAIN = 57.93, 58.40, 60.64
CLEAR, GREY = 1.8, 0.5
N_BOOT, BOOT_SEED = 2000, 0
RUNS = ('B', 'DAWF', 'TAU080')
PAIRS = (('DAWF', 'B'), ('TAU080', 'B'), ('DAWF', 'TAU080'))
COLOR = {'B': '#444444', 'DAWF': '#1f77e6', 'TAU080': '#f59120'}
DEFAULT_CLASSES = ['Bareland', 'Rangeland', 'Developed space', 'Road', 'Tree', 'Water', 'Agriculture land', 'Building']


# ---------------------------------------------------------------------------------------------------------------
# verdicts
# ---------------------------------------------------------------------------------------------------------------
def verdict_class(delta):
    """'ro' (|Δ| > 1.8) | 'xam' (0.5 <= |Δ| <= 1.8) | 'khong' (|Δ| < 0.5) | None (nan). Boundaries: spec table
    '0,5 đến 1,8' = grey, both ends included; |Δ| rounded to 1e-6 so 58.43 - 57.93 counts as exactly 0.5."""
    if delta is None or not math.isfinite(delta):
        return None
    a = round(abs(delta), 6)
    if a > CLEAR:
        return 'ro'
    if a >= GREY:
        return 'xam'
    return 'khong'


def verdict_text(delta, a, b):
    k = verdict_class(delta)
    if k is None:
        return 'chưa đủ số liệu'
    if k == 'khong':
        return 'không khác (|Δ| < 0,5)'
    who = '%s hơn %s' % (a, b) if delta > 0 else '%s kém %s' % (a, b)
    if k == 'ro':
        return 'khác biệt rõ: %s (|Δ| > 1,8)' % who
    return 'vùng xám: %s, cần thêm seed (0,5 ≤ |Δ| ≤ 1,8)' % who


DECISION_ROWS = [
    ('DAWF hơn B, và hơn TAU080', 'ngưỡng thích nghi có giá trị', 'DAWF làm host cho giải pháp của Huan'),
    ('Cả hai hơn B, ngang nhau', 'lợi ích đến từ hạ ngưỡng',
     'dùng τ = 0,80 làm host (đơn giản hơn); không viết "DAW cải thiện"'),
    ('TAU080 hơn DAWF', 't* thích nghi không giúp ở đây', 'xem log khởi động và t*; τ = 0,80 làm host'),
    ('Cả hai không hơn B', 'thêm pixel không đủ, nhãn sai triệt tiêu lợi ích', 'củng cố lý do cho R1 / góc nhìn thứ hai'),
    ('Cả hai kém B', 'nhãn sai gây hại', 'như trên; xem lớp nào giảm'),
]


def decision_matches(d_db, d_tb, d_dt):
    """Indices of DECISION_ROWS matched by the main-number differences. 'hơn' = Δ >= +0.5, 'kém' = Δ <= -0.5,
    'ngang' = |Δ| < 0.5 (grey-zone differences count as hơn/kém but the md flags them as needing more seeds)."""
    if any(d is None or not math.isfinite(d) for d in (d_db, d_tb, d_dt)):
        return []

    def better(d):
        return verdict_class(d) != 'khong' and d > 0

    def worse(d):
        return verdict_class(d) != 'khong' and d < 0

    m = []
    if better(d_db) and better(d_dt):
        m.append(0)
    if better(d_db) and better(d_tb) and verdict_class(d_dt) == 'khong':
        m.append(1)
    if worse(d_dt):
        m.append(2)
    if not better(d_db) and not better(d_tb) and not (worse(d_db) and worse(d_tb)):
        m.append(3)
    if worse(d_db) and worse(d_tb):
        m.append(4)
    return m


# ---------------------------------------------------------------------------------------------------------------
# reading
# ---------------------------------------------------------------------------------------------------------------
def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float('nan')


def _rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def load_run(tag, run_dir):
    """dict with eval rows by iter, train rows, config, npz paths; None if run_dir not given / absent."""
    if not run_dir:
        print('[collect_dawf] %s: không có đường dẫn run (bỏ qua)' % tag)
        return None
    if not os.path.isdir(run_dir):
        print('[collect_dawf] %s: thiếu thư mục %s' % (tag, run_dir))
        return None
    cfg = {}
    p = os.path.join(run_dir, 'config.json')
    if os.path.exists(p):
        with open(p, encoding='utf-8') as f:
            cfg = json.load(f)
    evals = {}
    for r in _rows(os.path.join(run_dir, 'eval_log.csv')):
        it = int(_f(r.get('iter')))
        evals[it] = r          # a re-evaluated iteration (resume) keeps the last row
    run = {'tag': tag, 'dir': run_dir, 'cfg': cfg, 'eval': evals,
           'train': _rows(os.path.join(run_dir, 'train_log.csv')),
           'finished': os.path.exists(os.path.join(run_dir, 'final_eval.json')),
           'npz': {it: os.path.join(run_dir, 'per_image', 'eval_it%06d.npz' % it) for it in MAIN_ITERS}}
    missing = [it for it in MAIN_ITERS if it not in evals]
    if missing:
        print('[collect_dawf] %s: eval_log.csv thiếu iter %s (run chưa xong?)' % (tag, missing))
    miss_npz = [it for it, q in run['npz'].items() if not os.path.exists(q)]
    if miss_npz:
        print('[collect_dawf] %s: thiếu per_image npz cho iter %s (không có KTC bootstrap)' % (tag, miss_npz))
    if not run['finished']:
        print('[collect_dawf] %s: chưa có final_eval.json (run chưa xong)' % tag)
    return run


def class_list(runs):
    for r in runs.values():
        if r is None:
            continue
        cn = r['cfg'].get('class_names')
        if cn:
            return list(cn)
        for row in r['eval'].values():
            cls = [k[len('iou_S_'):] for k in row if k.startswith('iou_S_')]
            if cls:
                return [c.replace('_', ' ') for c in cls]
    return list(DEFAULT_CLASSES)


def run_numbers(run, classes):
    """main / 20k numbers from eval_log.csv (nan where missing)."""
    ev = run['eval']
    out = {}
    for key, col in (('S', 'miou_student'), ('T', 'miou_teacher')):
        vals = [_f(ev[it].get(col)) if it in ev else float('nan') for it in MAIN_ITERS]
        out['main_' + key] = float(np.mean(vals)) if all(math.isfinite(v) for v in vals) else float('nan')
        out['sec_' + key] = _f(ev[SEC_ITER].get(col)) if SEC_ITER in ev else float('nan')
    for c in classes:
        k = 'iou_S_%s' % c.replace(' ', '_')
        vals = [_f(ev[it].get(k)) if it in ev else float('nan') for it in MAIN_ITERS]
        out['cls_main_' + c] = float(np.mean(vals)) if all(math.isfinite(v) for v in vals) else float('nan')
        out['cls_sec_' + c] = _f(ev[SEC_ITER].get(k)) if SEC_ITER in ev else float('nan')
    return out


# ---------------------------------------------------------------------------------------------------------------
# bootstrap
# ---------------------------------------------------------------------------------------------------------------
def load_npz(path):
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d['names'] = np.array([str(n) for n in d['names']])
    return d


def align(ref_names, names, cm, what):
    """Reorder cm (n,C,C) to ref_names; fail loudly if the image sets differ."""
    ref_names, names = list(ref_names), list(names)
    if ref_names == names:
        return cm
    if sorted(ref_names) != sorted(names) or len(set(names)) != len(names):
        a, b = set(ref_names), set(names)
        raise SystemExit('[collect_dawf] LỖI: tên ảnh val trong npz không khớp (%s): %d ảnh chỉ ở một bên, ví dụ %s. '
                         'Không ghép cặp được.' % (what, len(a ^ b), sorted(a ^ b)[:5]))
    pos = {n: k for k, n in enumerate(names)}
    return cm[[pos[n] for n in ref_names]]


def miou_batch(cm):
    """cm (..., C, C) -> mIoU in percent over classes with union > 0 (as mt_oem.engine.metrics.miou)."""
    cm = np.asarray(cm, dtype=np.float64)
    inter = np.diagonal(cm, axis1=-2, axis2=-1)
    union = cm.sum(-2) + cm.sum(-1) - inter
    ok = union > 0
    iou = np.where(ok, inter / np.where(ok, union, 1.0), 0.0)
    cnt = ok.sum(-1)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(cnt > 0, 100.0 * iou.sum(-1) / np.maximum(cnt, 1), np.nan)


def boot_counts(n, n_boot=N_BOOT, seed=BOOT_SEED):
    """(n_boot, n) multiplicity of each image in each resample; same for every run / checkpoint / pair."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    cnt = np.zeros((n_boot, n), dtype=np.float64)
    for b in range(n_boot):
        cnt[b] = np.bincount(idx[b], minlength=n)
    return cnt


def boot_miou(cnt, cm):
    """cnt (B,n), cm (n,C,C) -> mIoU of every resample (B,)."""
    n, c, _ = cm.shape
    tot = cnt @ cm.reshape(n, c * c).astype(np.float64)
    return miou_batch(tot.reshape(-1, c, c))


def paired_ci(cms_a, cms_b, n_boot=N_BOOT, seed=BOOT_SEED):
    """cms_a / cms_b: lists (one per checkpoint) of aligned (n,C,C) matrices. Statistic = mean over checkpoints of
    mIoU(a) - mIoU(b). Returns dict point (full set), lo, hi (2.5 / 97.5 percentiles), p_pos (share of resamples
    with Δ > 0)."""
    n = cms_a[0].shape[0]
    cnt = boot_counts(n, n_boot, seed)
    da = np.mean([boot_miou(cnt, c) for c in cms_a], axis=0)
    db = np.mean([boot_miou(cnt, c) for c in cms_b], axis=0)
    d = da - db
    point = float(np.mean([miou_batch(c.sum(0)) for c in cms_a]) - np.mean([miou_batch(c.sum(0)) for c in cms_b]))
    return {'point': point, 'lo': float(np.percentile(d, 2.5)), 'hi': float(np.percentile(d, 97.5)),
            'p_pos': float(np.mean(d > 0)), 'n_images': int(n), 'n_boot': int(n_boot)}


def load_cms(runs, key):
    """{tag: {iter: (names, cm)}} for the runs / checkpoints whose npz exist; checks class_names consistency."""
    out, cls_ref = {}, None
    for tag, r in runs.items():
        if r is None:
            continue
        for it, p in r['npz'].items():
            if not os.path.exists(p):
                continue
            z = load_npz(p)
            if key not in z:
                raise SystemExit('[collect_dawf] LỖI: %s không có khóa %s' % (p, key))
            if 'class_names' in z:
                cn = [str(c) for c in z['class_names']]
                if cls_ref is None:
                    cls_ref = (cn, p)
                elif cn != cls_ref[0]:
                    raise SystemExit('[collect_dawf] LỖI: class_names khác nhau giữa %s và %s' % (cls_ref[1], p))
            out.setdefault(tag, {})[it] = (z['names'], z[key])
    return out


def pair_ci(cms, a, b, iters, n_boot=N_BOOT):
    if a not in cms or b not in cms or any(it not in cms[a] or it not in cms[b] for it in iters):
        return None
    ref = cms[a][iters[0]][0]
    A = [align(ref, cms[a][it][0], cms[a][it][1], '%s it%d' % (a, it)) for it in iters]
    B = [align(ref, cms[b][it][0], cms[b][it][1], '%s it%d vs %s' % (b, it, a)) for it in iters]
    return paired_ci(A, B, n_boot=n_boot)


# ---------------------------------------------------------------------------------------------------------------
# outputs
# ---------------------------------------------------------------------------------------------------------------
def _fmt(v, nd=2, sign=False):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return '–'
    s = ('%+.' + str(nd) + 'f') % v if sign else ('%.' + str(nd) + 'f') % v
    return s.replace('-', '−')


def _md(text):
    return text.replace('|', '\\|')     # a '|' inside a markdown table cell must be escaped


def _csv(v):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return ''
    return '%.4f' % v if isinstance(v, float) else v


def collect(b_run=None, dawf_run=None, tau080_run=None, out='.', n_boot=N_BOOT, figures=True):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except (AttributeError, ValueError):
        pass
    os.makedirs(out, exist_ok=True)
    runs = {'B': load_run('B', b_run), 'DAWF': load_run('DAWF', dawf_run), 'TAU080': load_run('TAU080', tau080_run)}
    classes = class_list(runs)
    nums = {}
    for tag in RUNS:
        if runs[tag] is not None:
            nums[tag] = run_numbers(runs[tag], classes)
            nums[tag]['source'] = 'run'
    if 'B' not in nums or not math.isfinite(nums['B']['main_S']):
        print('[collect_dawf] B: dùng số tham chiếu spec §9 (chính %.2f, 20k %.2f)' % (B_REF_MAIN, B_REF_20K))
        nums['B'] = {'main_S': B_REF_MAIN, 'sec_S': B_REF_20K, 'main_T': float('nan'), 'sec_T': float('nan'),
                     'source': 'tham chiếu spec §9'}
        runs['B'] = runs['B'] if runs['B'] is not None and runs['B']['eval'] else None
    elif abs(nums['B']['main_S'] - B_REF_MAIN) > 0.01:
        print('[collect_dawf] CẢNH BÁO: B run cho số chính %.2f, khác mốc spec %.2f' % (nums['B']['main_S'], B_REF_MAIN))

    # paired bootstrap
    ci = {}
    cms_S = load_cms(runs, 'cm_S')
    for a, b in PAIRS:
        ci[(a, b, 'main')] = pair_ci(cms_S, a, b, MAIN_ITERS, n_boot) if n_boot else None
        ci[(a, b, 'sec')] = pair_ci(cms_S, a, b, (SEC_ITER,), n_boot) if n_boot else None

    diffs = {}
    for a, b in PAIRS:
        d = {}
        for k in ('main_S', 'sec_S', 'main_T', 'sec_T'):
            va, vb = nums.get(a, {}).get(k, float('nan')), nums.get(b, {}).get(k, float('nan'))
            d[k] = va - vb if (math.isfinite(va) and math.isfinite(vb)) else float('nan')
        for c in classes:
            for k in ('cls_main_' + c, 'cls_sec_' + c):
                va, vb = nums.get(a, {}).get(k, float('nan')), nums.get(b, {}).get(k, float('nan'))
                d[k] = va - vb if (math.isfinite(va) and math.isfinite(vb)) else float('nan')
        d['verdict_main'] = verdict_text(d['main_S'], a, b)
        d['verdict_sec'] = verdict_text(d['sec_S'], a, b)
        diffs[(a, b)] = d

    # the bootstrap point estimate (npz) must match the eval_log.csv difference (same confusion matrices)
    for a, b in PAIRS:
        for key, dk in (('main', 'main_S'), ('sec', 'sec_S')):
            c, de = ci[(a, b, key)], diffs[(a, b)][dk]
            if c and math.isfinite(de) and abs(c['point'] - de) > 0.05:
                print('[collect_dawf] CẢNH BÁO: %s−%s (%s): Δ từ npz %.3f ≠ Δ từ eval_log.csv %.3f' % (
                    a, b, key, c['point'], de))
                c['mismatch'] = True
    write_csv(out, runs, nums, diffs, ci, classes)
    matched = decision_matches(diffs[('DAWF', 'B')]['main_S'], diffs[('TAU080', 'B')]['main_S'],
                               diffs[('DAWF', 'TAU080')]['main_S'])
    write_md(out, runs, nums, diffs, ci, classes, matched, n_boot)
    if figures:
        for name, fn in (('compare_miou_curve.png', plot_miou), ('compare_per_class.png', plot_per_class),
                         ('compare_tstar.png', plot_tstar)):
            try:
                fn(out, runs, nums, classes)
            except Exception as e:  # noqa: BLE001
                print('[collect_dawf] hình %s lỗi: %s: %s' % (name, type(e).__name__, e))
    # console summary
    for tag in RUNS:
        n = nums.get(tag)
        print('[collect_dawf] %-6s chính %s | 20k %s | teacher chính %s' % (
            tag, _fmt(n['main_S']) if n else '–', _fmt(n['sec_S']) if n else '–', _fmt(n['main_T']) if n else '–'))
    for a, b in PAIRS:
        d, c = diffs[(a, b)], ci[(a, b, 'main')]
        print('[collect_dawf] %s−%s: Δ chính %s %s → %s' % (
            a, b, _fmt(d['main_S'], sign=True), '[KTC95 %s, %s]' % (_fmt(c['lo'], sign=True), _fmt(c['hi'], sign=True))
            if c else '', d['verdict_main']))
    print('[collect_dawf] Một seed: mọi kết luận là thăm dò. -> %s' % out)
    return {'nums': nums, 'diffs': diffs, 'ci': ci, 'matched': matched}


def write_csv(out, runs, nums, diffs, ci, classes):
    cls_cols = ['iou_S_20k_%s' % c.replace(' ', '_') for c in classes] + \
               ['iou_S_main_%s' % c.replace(' ', '_') for c in classes]
    fields = ['row', 'kind', 'source', 'miou_student_main', 'miou_student_20k', 'miou_teacher_main',
              'miou_teacher_20k', 'ci95_main_lo', 'ci95_main_hi', 'p_delta_pos_main', 'ci95_20k_lo', 'ci95_20k_hi',
              'n_val_images', 'n_boot', 'verdict_main', 'verdict_20k', 'finished', 'run_dir'] + cls_cols
    with open(os.path.join(out, 'results_summary.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for tag in RUNS:
            n = nums.get(tag)
            r = runs.get(tag)
            row = {'row': tag, 'kind': 'run', 'source': n['source'] if n else 'thiếu',
                   'finished': (int(r['finished']) if r else ''), 'run_dir': r['dir'] if r else ''}
            if n:
                row.update({'miou_student_main': _csv(n['main_S']), 'miou_student_20k': _csv(n['sec_S']),
                            'miou_teacher_main': _csv(n['main_T']), 'miou_teacher_20k': _csv(n['sec_T'])})
                for c in classes:
                    row['iou_S_20k_%s' % c.replace(' ', '_')] = _csv(n.get('cls_sec_' + c, float('nan')))
                    row['iou_S_main_%s' % c.replace(' ', '_')] = _csv(n.get('cls_main_' + c, float('nan')))
            w.writerow(row)
        for a, b in PAIRS:
            d = diffs[(a, b)]
            cm_, cs_ = ci[(a, b, 'main')], ci[(a, b, 'sec')]
            row = {'row': '%s-%s' % (a, b), 'kind': 'diff', 'source': 'Δ',
                   'miou_student_main': _csv(d['main_S']), 'miou_student_20k': _csv(d['sec_S']),
                   'miou_teacher_main': _csv(d['main_T']), 'miou_teacher_20k': _csv(d['sec_T']),
                   'verdict_main': d['verdict_main'], 'verdict_20k': d['verdict_sec']}
            if cm_:
                row.update({'ci95_main_lo': _csv(cm_['lo']), 'ci95_main_hi': _csv(cm_['hi']),
                            'p_delta_pos_main': _csv(cm_['p_pos']), 'n_val_images': cm_['n_images'],
                            'n_boot': cm_['n_boot']})
            if cs_:
                row.update({'ci95_20k_lo': _csv(cs_['lo']), 'ci95_20k_hi': _csv(cs_['hi'])})
            for c in classes:
                row['iou_S_20k_%s' % c.replace(' ', '_')] = _csv(d['cls_sec_' + c])
                row['iou_S_main_%s' % c.replace(' ', '_')] = _csv(d['cls_main_' + c])
            w.writerow(row)


def write_md(out, runs, nums, diffs, ci, classes, matched, n_boot=N_BOOT):
    L = ['# Kết quả B / DAWF / TAU080 (spec §9)', '',
         '**Một seed: mọi kết luận là thăm dò.** KTC 95%% bootstrap ghép cặp theo ảnh val (%d lần lấy mẫu, seed %d) '
         'chỉ phản ánh việc chọn ảnh val, không phản ánh dao động giữa các seed.' % (n_boot, BOOT_SEED), '',
         'Số chính = trung bình mIoU **student** ở 16k, 18k, 20k. Số phụ = mIoU student ở 20k. '
         'Mốc: B = %.2f (20k: %.2f), O2 (trần khi biết GT) = %.2f.' % (B_REF_MAIN, B_REF_20K, O2_REF_MAIN), '',
         '## Từng run', '',
         '| Run | Nguồn | Student chính (16–20k) | Student 20k | Teacher chính | Teacher 20k | Xong |',
         '|---|---|---|---|---|---|---|']
    for tag in RUNS:
        n, r = nums.get(tag), runs.get(tag)
        if n is None:
            L.append('| %s | thiếu | – | – | – | – | – |' % tag)
            continue
        L.append('| %s | %s | **%s** | %s | %s | %s | %s |' % (
            tag, n['source'], _fmt(n['main_S']), _fmt(n['sec_S']), _fmt(n['main_T']), _fmt(n['sec_T']),
            ('có' if r['finished'] else 'chưa') if r else '–'))
    L += ['', '## Hiệu số', '',
          '| Hiệu | Δ chính | KTC 95% (chính) | P(Δ>0) | Đọc là (chính) | Δ 20k | KTC 95% (20k) | Đọc là (20k) |',
          '|---|---|---|---|---|---|---|---|']
    for a, b in PAIRS:
        d, c1, c2 = diffs[(a, b)], ci[(a, b, 'main')], ci[(a, b, 'sec')]
        L.append('| %s − %s | **%s** | %s | %s | %s | %s | %s | %s |' % (
            a, b, _fmt(d['main_S'], sign=True),
            '[%s, %s]' % (_fmt(c1['lo'], sign=True), _fmt(c1['hi'], sign=True)) if c1 else '–',
            _fmt(c1['p_pos'], 3) if c1 else '–', _md(d['verdict_main']), _fmt(d['sec_S'], sign=True),
            '[%s, %s]' % (_fmt(c2['lo'], sign=True), _fmt(c2['hi'], sign=True)) if c2 else '–', _md(d['verdict_sec'])))
    if any(c and c.get('mismatch') for c in ci.values()):
        L += ['', '**Cảnh báo:** Δ tính lại từ per_image/*.npz khác Δ từ eval_log.csv quá 0,05 điểm ở ít nhất một hiệu '
                  '(xem log); KTC bootstrap được tính quanh Δ của npz.']
    L += ['', 'Ngưỡng đọc |Δ|: > 1,8 khác biệt rõ; 0,5 đến 1,8 vùng xám (cần thêm seed trước khi kết luận); '
              '< 0,5 không khác.', '',
          '## Bảng quyết định (spec §9)', '']
    if matched:
        grey = [k for k in (('DAWF', 'B'), ('TAU080', 'B'), ('DAWF', 'TAU080'))
                if verdict_class(diffs[k]['main_S']) == 'xam']
        note = ' Dòng khớp được **tô đậm** và đánh dấu ▶.'
        if grey:
            note += ' Lưu ý: %s ở vùng xám, nên dòng khớp chỉ là gợi ý, cần thêm seed.' % ', '.join(
                '%s − %s' % k for k in grey)
        L.append('Quy ước: "hơn" = Δ ≥ +0,5; "kém" = Δ ≤ −0,5; "ngang" = |Δ| < 0,5 (trên số chính).' + note)
    else:
        L.append('Chưa khớp được dòng nào (thiếu run hoặc thiếu số ở 16k/18k/20k).')
    L += ['', '| | Kết quả | Ý nghĩa | Bước tiếp |', '|---|---|---|---|']
    for k, (res, mean, nxt) in enumerate(DECISION_ROWS):
        if k in matched:
            L.append('| ▶ | **%s** | **%s** | **%s** |' % (res, mean, nxt))
        else:
            L.append('|  | %s | %s | %s |' % (res, mean, nxt))
    # per class
    L += ['', '## IoU từng lớp, student (trung bình 16k/18k/20k; trong ngoặc: 20k)', '']
    present = [t for t in RUNS if nums.get(t) and any(math.isfinite(nums[t].get('cls_main_' + c, float('nan')))
                                                      for c in classes)]
    if present:
        hdr = '| Lớp | ' + ' | '.join(present) + ' | ' + ' | '.join('%s − %s' % p for p in PAIRS) + ' |'
        L += [hdr, '|' + '---|' * (1 + len(present) + len(PAIRS))]
        for c in classes:
            name = '**%s** ⚠' % c if c == 'Bareland' else c
            cells = ['%s (%s)' % (_fmt(nums[t]['cls_main_' + c]), _fmt(nums[t]['cls_sec_' + c])) for t in present]
            dcells = ['%s (%s)' % (_fmt(diffs[p]['cls_main_' + c], sign=True), _fmt(diffs[p]['cls_sec_' + c], sign=True))
                      for p in PAIRS]
            L.append('| %s | %s | %s |' % (name, ' | '.join(cells), ' | '.join(dcells)))
        L.append('')
        L.append('⚠ Bareland: lớp cần chú ý (spec §9).')
    else:
        L.append('Chưa có IoU từng lớp (thiếu eval_log.csv).')
    L += ['', '## Thiếu', '']
    miss = []
    for tag in RUNS:
        r = runs.get(tag)
        if r is None:
            miss.append('- %s: chưa có run dir%s' % (tag, ' (dùng số tham chiếu)' if tag == 'B' else ''))
            continue
        mi = [it for it in MAIN_ITERS if it not in r['eval']]
        mn = [it for it in MAIN_ITERS if not os.path.exists(r['npz'][it])]
        if mi:
            miss.append('- %s: eval_log.csv thiếu iter %s' % (tag, mi))
        if mn:
            miss.append('- %s: thiếu per_image npz iter %s' % (tag, mn))
        if not r['finished']:
            miss.append('- %s: chưa có final_eval.json' % tag)
    L += miss or ['- không thiếu gì']
    L += ['', 'Hình: compare_miou_curve.png, compare_per_class.png, compare_tstar.png.', '']
    with open(os.path.join(out, 'results_summary.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L))


# ---------------------------------------------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------------------------------------------
def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def plot_miou(out, runs, nums, classes):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    ax.axvspan(MAIN_ITERS[0] - 300, MAIN_ITERS[-1] + 300, color='#ffd966', alpha=0.25, lw=0,
               label='cửa sổ số chính (16k–20k)')
    for tag in RUNS:
        r = runs.get(tag)
        if r is None or not r['eval']:
            continue
        its = sorted(r['eval'])
        ax.plot(its, [_f(r['eval'][i].get('miou_student')) for i in its], 'o-', lw=2.2, color=COLOR[tag],
                label='%s student (chính %s)' % (tag, _fmt(nums[tag]['main_S'])))
        ax.plot(its, [_f(r['eval'][i].get('miou_teacher')) for i in its], 's--', lw=1.0, ms=3, color=COLOR[tag],
                alpha=0.6, label='%s teacher' % tag)
    ax.axhline(B_REF_MAIN, color=COLOR['B'], lw=1.0, ls=':', label='B số chính = %s' % _fmt(B_REF_MAIN))
    ax.axhline(O2_REF_MAIN, color='#2ea043', lw=1.0, ls='-.', label='O2 (trần biết GT) = %s' % _fmt(O2_REF_MAIN))
    ax.set_xlabel('iteration')
    ax.set_ylabel('mIoU val (%)')
    ax.set_title('mIoU student (liền) / teacher (đứt) — B, DAWF, TAU080 (một seed: thăm dò)')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=2, loc='lower right')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'compare_miou_curve.png'), dpi=90)
    plt.close(fig)


def plot_per_class(out, runs, nums, classes):
    plt = _plt()
    present = [t for t in RUNS if nums.get(t) and any(math.isfinite(nums[t].get('cls_main_' + c, float('nan')))
                                                      for c in classes)]
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True, gridspec_kw={'height_ratios': [1.4, 1]})
    xs = np.arange(len(classes))
    wb = 0.8 / max(len(present), 1)
    ax = axes[0]
    for j, t in enumerate(present):
        v = [nums[t]['cls_main_' + c] for c in classes]
        bars = ax.bar(xs + (j - (len(present) - 1) / 2) * wb, v, wb, color=COLOR[t], label=t)
        for b_, y in zip(bars, v):
            if math.isfinite(y):
                ax.text(b_.get_x() + b_.get_width() / 2, y, '%.1f' % y, ha='center', va='bottom', fontsize=6.5)
    ax.set_ylabel('IoU student (%), TB 16k/18k/20k')
    ax.set_title('IoU từng lớp — B, DAWF, TAU080 (một seed: thăm dò)')
    ax.grid(alpha=0.3, axis='y')
    if present:
        top = np.nanmax([nums[t]['cls_main_' + c] for t in present for c in classes])
        if math.isfinite(top):
            ax.set_ylim(0, top * 1.18 + 1)
        ax.legend(fontsize=8, ncol=len(present), loc='upper center')
    ax = axes[1]
    pairs = [p for p in PAIRS if p[0] in present and p[1] in present]
    wd = 0.8 / max(len(pairs), 1)
    pcol = {('DAWF', 'B'): COLOR['DAWF'], ('TAU080', 'B'): COLOR['TAU080'], ('DAWF', 'TAU080'): '#7a3e9d'}
    for j, (a, b) in enumerate(pairs):
        v = [nums[a]['cls_main_' + c] - nums[b]['cls_main_' + c] for c in classes]
        bars = ax.bar(xs + (j - (len(pairs) - 1) / 2) * wd, v, wd, color=pcol[(a, b)], label='%s − %s' % (a, b))
        for b_, y in zip(bars, v):
            if math.isfinite(y):
                ax.text(b_.get_x() + b_.get_width() / 2, y, '%+.1f' % y, ha='center',
                        va='bottom' if y >= 0 else 'top', fontsize=6.5)
    ax.axhline(0, color='k', lw=0.8)
    for s in (1, -1):
        ax.axhline(s * GREY, color='grey', lw=0.6, ls=':')
        ax.axhline(s * CLEAR, color='grey', lw=0.6, ls='--')
    ax.set_ylabel('Δ IoU (điểm)')
    ax.grid(alpha=0.3, axis='y')
    if pairs:
        ax.legend(fontsize=8)
    ax.set_xticks(xs)
    ax.set_xticklabels([c + ('\n(chú ý)' if c == 'Bareland' else '') for c in classes], fontsize=9)
    for lab in ax.get_xticklabels():
        if lab.get_text().startswith('Bareland'):
            lab.set_color('#d7263d')
            lab.set_fontweight('bold')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'compare_per_class.png'), dpi=90)
    plt.close(fig)


def plot_tstar(out, runs, nums, classes):
    plt = _plt()
    from mt_dawf.viz import WARMUP_LABEL, WARMUP_REF
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={'width_ratios': [1.6, 1]})
    for ax, zoom in ((axes[0], False), (axes[1], True)):
        for tag, key, st, lw, lab in (('DAWF', 't_star', '-', 2.0, 'DAWF t*'),
                                      ('DAWF', 'thr_used', '--', 1.0, 'DAWF thr_used'),
                                      ('TAU080', 't_star', '-', 1.6, 'TAU080 t* bóng (chỉ ghi log)'),
                                      ('TAU080', 'thr_used', '--', 1.0, 'TAU080 thr_used')):
            r = runs.get(tag)
            if r is None or not r['train']:
                continue
            rows = [q for q in r['train'] if _f(q.get(key)) == _f(q.get(key))]
            if zoom:
                rows = [q for q in rows if _f(q.get('iter')) <= 1000]
            if rows:
                ax.plot([_f(q['iter']) for q in rows], [_f(q[key]) for q in rows], ls=st, lw=lw, color=COLOR[tag],
                        label=lab, alpha=1.0 if key == 't_star' else 0.7)
        if zoom:
            rx, ry = zip(*WARMUP_REF)
            ax.plot(rx, ry, 'D:', color='#7a3e9d', ms=5, lw=1.2, label=WARMUP_LABEL)
            ax.set_xlim(0, 1000)
        for v in (0.95, 0.80):
            ax.axhline(v, color='grey', lw=0.7, ls=':')
        ax.set_ylim(0, 1.05)
        ax.set_xlabel('iteration')
        ax.grid(alpha=0.3)
    axes[0].set_ylabel('ngưỡng')
    axes[0].set_title('t* của DAWF và t* bóng của TAU080')
    axes[1].set_title('Phóng to 1000 iter đầu')
    if axes[1].get_legend_handles_labels()[0]:
        axes[1].legend(fontsize=7, loc='lower right')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'compare_tstar.png'), dpi=90)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--b_run', default='', help='run dir of B (mt_none, it20000, seed0); empty = spec reference')
    p.add_argument('--dawf_run', default='')
    p.add_argument('--tau080_run', default='')
    p.add_argument('--out', required=True)
    p.add_argument('--n_boot', type=int, default=N_BOOT, help='0 = no bootstrap')
    a = p.parse_args(argv)
    return collect(a.b_run, a.dawf_run, a.tau080_run, a.out, n_boot=a.n_boot)


if __name__ == '__main__':
    main()
