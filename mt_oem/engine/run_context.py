"""Run bookkeeping of one mean-teacher run: config.json, resume, CSV logs, checkpoints, session time limit,
evaluation outputs (CSV, teacher checkpoints, panels, plots), final_eval.json and the TRIAL report.

Origin (PROVENANCE.md): the small utilities in the first section (CsvLog, write_json/read_json, atomic_torch_save,
rng_state/set_rng_state, git_commit, disk_free_gb, file_hash) are taken from Huan's own util/run_utils.py in
CCVC_Demo (commit b44dc57); RunContext itself is rewritten for an iteration-based mean-teacher run.

Exit codes used by train.py: 0 finished / trial done, 3 stopped for resume (session limit or SIGTERM),
4 stop rule of spec 9 (NaN loss, class collapse, CUDA OOM in training), 2 configuration problem, 1 other error.
"""
import csv
import hashlib
import json
import logging
import math
import os
import random
import shutil
import subprocess
import sys
import time
import zipfile

import numpy as np
import torch

from mt_oem.engine.dist import all_gather_object, any_flag, barrier, broadcast_object

CKPT_LAST, CKPT_FINAL, CKPT_FINAL_T = 'last.pth', 'final.pth', 'final_teacher.pth'
KAGGLE_SESSION_HOURS = 12.0
KEEP_TEACHER_ITERS = (2000, 6000, 10000, 20000)          # spec 5: kept when disk runs short
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))

# settings that change the optimisation or the data: a resume with a different value is refused
RESUME_KEYS = ['split', 'split_seed', 'oracle', 'weight_fn_version', 'iters', 'seed', 'tau', 'ema_alpha',
               'lambda_u', 'ramp_iters', 'base_lr', 'lr_backbone', 'lr_head', 'momentum', 'weight_decay',
               'poly_power', 'batch_size', 'world_size', 'crop_size', 'amp', 'arch', 'eval_every',
               'ratio_range', 'strong_aug', 'cutmix_p', 'n_labeled', 'n_unlabeled', 'n_val', 'iters_per_epoch',
               'labeled_md5', 'unlabeled_md5', 'val_md5']

# column "nguồn" of config.json (spec 3)
SOURCES = {
    'base_lr': 'CCVC paper 4.2 / upstream README (lr 0.001)',
    'lr_backbone': 'CCVC upstream (backbone x1)', 'lr_head': 'CCVC upstream (rest x10)',
    'momentum': 'CCVC upstream (0.9)', 'weight_decay': 'CCVC upstream (1e-4)', 'poly_power': 'CCVC upstream (0.9)',
    'batch_size': 'CCVC Kaggle runs: 2 labeled + 2 unlabeled per GPU, lr not scaled',
    'crop_size': 'CCVC paper 4.2 (512)',
    'tau': 'FixMatch (Sohn et al., NeurIPS 2020); UniMatch (Yang et al., CVPR 2023): 0.95 on softmax',
    'ema_alpha': 'Mean Teacher (Tarvainen & Valpola, NeurIPS 2017): a_t = min(1 - 1/(t+1), alpha)',
    'lambda_u': 'design choice (spec 3): 1, linear ramp over 1 epoch, same for every run',
    'iters': 'Huan 08/12: T = 20000 for every run', 'eval_every': 'spec 6 (2000 + last iteration)',
    'strong_aug': 'spec 2.2: ColorJitter(0.5,0.5,0.5,0.25) p0.8, Grayscale p0.2, blur p0.5',
    'cutmix_p': 'spec 2.2: CutMix p = 1.0 inside the unlabeled batch',
    'ratio_range': 'CCVC / UniMatch weak aug: random resize 0.5-2.0, crop, hflip',
}


# ----------------------------------------------------------------------------------------------
# small utilities (from Huan's CCVC_Demo util/run_utils.py)
# ----------------------------------------------------------------------------------------------
def get_logger(save_path, main):
    logger = logging.getLogger('mt_run')
    logger.handlers.clear()
    logger.propagate = False
    if main:
        logger.setLevel(logging.INFO)
        fmt = logging.Formatter('[%(asctime)s] %(message)s', '%m-%d %H:%M:%S')
        for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(os.path.join(save_path, 'log.txt'),
                                                                        encoding='utf-8')):
            h.setFormatter(fmt)
            logger.addHandler(h)
    else:
        logger.setLevel(logging.WARNING)
        logger.addHandler(logging.NullHandler())
    return logger


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def write_json(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=_json_default)
    os.replace(tmp, path)


def read_json(path, default=None):
    if not path or not os.path.exists(path):
        return default
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def file_hash(path, algo='md5'):
    if not path or not os.path.exists(path):
        return None
    h = hashlib.new(algo)
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def git_commit(cwd=REPO_ROOT):
    packaged = os.path.join(cwd, 'CODE_COMMIT')            # written by tools/make_kaggle_package.sh
    if not os.path.isdir(os.path.join(cwd, '.git')) and os.path.exists(packaged):
        return open(packaged).read().strip() + ' (from mt_oem.zip)', False
    try:
        out = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=cwd, capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=cwd,
                               capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None, bool(dirty.stdout.strip()) if out.stdout.strip() else None
    except Exception:  # noqa: BLE001
        return None, None


def disk_free_gb(path):
    try:
        return shutil.disk_usage(path).free / 1024 ** 3
    except OSError:
        return float('nan')


class CsvLog(object):
    """Append-only CSV with a fixed header; rows past a resume point can be dropped."""

    def __init__(self, path, fields):
        self.path, self.fields = path, list(fields)

    def write(self, row):
        new = not os.path.exists(self.path)
        with open(self.path, 'a', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=self.fields, extrasaction='ignore')
            if new:
                w.writeheader()
            w.writerow({k: _fmt(row.get(k)) for k in self.fields})

    def truncate(self, keep):
        if not os.path.exists(self.path):
            return 0
        rows = self.rows()
        kept = [r for r in rows if keep(r)]
        with open(self.path, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=self.fields, extrasaction='ignore')
            w.writeheader()
            w.writerows(kept)
        return len(rows) - len(kept)

    def rows(self):
        if not os.path.exists(self.path):
            return []
        with open(self.path, newline='', encoding='utf-8') as f:
            return list(csv.DictReader(f))


def _fmt(v):
    if isinstance(v, float):
        return '' if math.isnan(v) else '%.6g' % v
    return '' if v is None else v


def rng_state():
    st = {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state()}
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        st['cuda'] = torch.cuda.get_rng_state()
    return st


def set_rng_state(st):
    random.setstate(st['python'])
    np.random.set_state(st['numpy'])
    torch.set_rng_state(st['torch'])
    if 'cuda' in st and torch.cuda.is_available():
        torch.cuda.set_rng_state(st['cuda'])


def atomic_torch_save(obj, path):
    """Write to path.tmp, fsync, then rename: a kill during the save leaves the previous file intact."""
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


# ----------------------------------------------------------------------------------------------
# new code
# ----------------------------------------------------------------------------------------------
def code_snapshot(out_zip):
    """Zip of the code that produced the run (mt_oem/, tools/, configs/, third_party/, run_baseline.sh)."""
    with zipfile.ZipFile(out_zip, 'w', zipfile.ZIP_DEFLATED) as z:
        for top in ('mt_oem', 'tools', 'configs', 'third_party', 'run_baseline.sh', 'PROVENANCE.md'):
            p = os.path.join(REPO_ROOT, top)
            if os.path.isfile(p):
                z.write(p, top)
            for dp, dns, fns in os.walk(p):
                dns[:] = [d for d in dns if d != '__pycache__']
                for fn in sorted(fns):
                    if fn.endswith(('.py', '.sh', '.yaml', '.md', 'LICENSE')):
                        full = os.path.join(dp, fn)
                        z.write(full, os.path.relpath(full, REPO_ROOT))
    return file_hash(out_zip, 'sha256')


def pick_vis_ids(val_ids, seen_cities, n=4, seed=0):
    """n fixed val images: half from seen cities, half from unseen ones when possible (RandomState(seed))."""
    from mt_oem.data.cities import city_of
    rs = np.random.RandomState(seed)
    seen = [v for v in val_ids if city_of(v) in set(seen_cities)]
    unseen = [v for v in val_ids if city_of(v) not in set(seen_cities)]
    k_seen = min(len(seen), n // 2)
    k_unseen = min(len(unseen), n - k_seen)
    k_seen = min(len(seen), n - k_unseen)
    pick = []
    if k_seen:
        pick += [seen[j] for j in sorted(rs.choice(len(seen), k_seen, replace=False))]
    if k_unseen:
        pick += [unseen[j] for j in sorted(rs.choice(len(unseen), k_unseen, replace=False))]
    return pick


class StopRun(RuntimeError):
    """A stop rule of spec 9 (exit code 4)."""


class ConfigError(ValueError):
    """Configuration problem, e.g. a resume with different settings (exit code 2)."""


def write_status(save, code, message, it=None, name='run_status.json'):
    write_json(os.path.join(save, name), {'code': code, 'message': message, 'iter': it,
                                          'time': time.strftime('%Y-%m-%d %H:%M:%S')})


def dir_size_gb(path):
    tot = 0
    for dp, _, fns in os.walk(path):
        for fn in fns:
            try:
                tot += os.path.getsize(os.path.join(dp, fn))
            except OSError:
                pass
    return tot / 1024 ** 3


class RunContext(object):

    def __init__(self, args, cfg, di, logger):
        self.a, self.cfg, self.di, self.logger = args, cfg, di, logger
        self.main = di.main
        self.save = args.save_path
        self.trial = args.trial_iters > 0
        self.nclass = cfg['nclass']
        self.class_names = cfg['class_names']
        self.cls = [c.replace(' ', '_') for c in self.class_names]
        self.session_start = args.session_start or time.time()
        self.iter_times = []
        self._win = None
        self._t_last = None
        self.eval_mode_state = None
        self.last_eval_s = None
        self.last_ckpt_s = 30.0
        self.stop_signal = False
        self.train_csv = CsvLog(os.path.join(self.save, 'train_log.csv'), [
            'iter', 'epoch', 'lr_backbone', 'lr_head', 'L_sup', 'L_u', 'lambda_u', 'L_total', 'ema_a', 's_per_iter',
            'frac_conf', 'w_mean', 'kish', 'frac_conf_wrong', 'frac_unconf_right'])
        self.eval_csv = CsvLog(os.path.join(self.save, 'eval_log.csv'), [
            'iter', 'epoch', 'eval_mode', 'eval_time_s', 'n_val', 'n_val_seen', 'n_val_unseen',
            'miou_student', 'miou_teacher', 'miou_student_seen', 'miou_student_unseen', 'miou_teacher_seen',
            'miou_teacher_unseen', 'zone_conf_right', 'zone_conf_wrong', 'zone_unconf_right', 'zone_unconf_wrong',
            'pred_max_frac'] + ['iou_S_%s' % c for c in self.cls] + ['iou_T_%s' % c for c in self.cls])

    # ------------------------------------------------------------------------------------------
    def build_config(self, info):
        a = self.a
        commit, dirty = git_commit()
        gpus = [torch.cuda.get_device_name(k) for k in range(torch.cuda.device_count())] \
            if self.di.device.type == 'cuda' else ['cpu']
        c = dict(info)
        c.update({
            'split': a.split, 'split_seed': a.split_seed, 'oracle': a.oracle, 'weight_fn': a.oracle,
            'weight_fn_version': info.get('weight_fn_version'), 'iters': a.iters, 'seed': a.seed,
            'tau': a.tau, 'ema_alpha': a.ema, 'lambda_u': a.lambda_u, 'ramp_iters': info['ramp_iters'],
            'base_lr': a.base_lr, 'lr_backbone': a.lr_backbone, 'lr_head': a.lr_head, 'momentum': a.momentum,
            'weight_decay': a.weight_decay, 'poly_power': a.poly_power, 'batch_size': a.batch_size,
            'world_size': self.di.world_size, 'effective_batch': '%d labeled + %d unlabeled' % (
                a.batch_size * self.di.world_size, a.batch_size * self.di.world_size),
            'crop_size': a.crop_size, 'amp': a.amp, 'arch': a.arch, 'eval_every': a.eval_every,
            'ema_step_convention': 'a_t with t = optimizer steps done including the current one (a_1 = 0.5)',
            'lu_normalisation': 'per GPU: sum over the local batch / local |Omega|, gradients averaged by DDP',
            'ckpt_every': a.ckpt_every, 'ratio_range': [0.5, 2.0], 'strong_aug': info['strong_aug'],
            'cutmix_p': a.cutmix_p, 'max_session_hours': a.max_session_hours, 'safety_min': a.safety_min,
            'trial_iters': a.trial_iters, 'log_every': a.log_every, 'device': str(self.di.device),
            'dist_backend': self.di.backend, 'gpus': gpus, 'torch': torch.__version__, 'cuda': torch.version.cuda,
            'python': sys.version.split()[0], 'cudnn_benchmark': torch.backends.cudnn.benchmark,
            'code_commit': commit, 'code_dirty': dirty,
            'unimatch_commit': '0324f3dd4a22128105a5eb135d2586c0bb3cc647',
            'ccvc_demo_commit': 'b44dc57 (Huan-written files only, see PROVENANCE.md)',
            'class_names': self.class_names, 'palette': self.cfg.get('palette'), 'sources': SOURCES,
            'main_metric': 'student mIoU at the last iteration (teacher and best-on-val: reference only)',
        })
        return c

    def start(self, student, teacher, optimizer, scaler, info):
        """Write config.json (new run) or resume from last.pth. Returns the number of iterations already done."""
        a = self.a
        cfg_now = self.build_config(info)
        cfg_path = os.path.join(self.save, 'config.json')
        last = os.path.join(self.save, CKPT_LAST)
        start_it = 0
        self.resumed = False
        if (not self.trial) and os.path.exists(last):
            old = read_json(cfg_path, {})
            diff = [(k, old.get(k), cfg_now.get(k)) for k in RESUME_KEYS if old.get(k) != cfg_now.get(k)]
            if diff:
                raise ConfigError('resume blocked: configuration differs from %s\n%s\nUse the original settings, or '
                                 '--force to start this run again (the old directory is renamed).' % (
                                     cfg_path, '\n'.join('  %s: saved=%r now=%r' % d for d in diff)))
            ck = torch.load(last, map_location='cpu', weights_only=False)
            from mt_oem.engine.dist import unwrap
            unwrap(student).load_state_dict(ck['student'])
            teacher.load_state_dict(ck['teacher'])
            optimizer.load_state_dict(ck['optimizer'])
            scaler.load_state_dict(ck['scaler'])
            start_it = int(ck['iter'])
            self.resumed = True
            self.eval_mode_state = ck.get('eval_mode_state')
            self._win = ck.get('log_window')
            if ck.get('rng') and len(ck['rng']) == self.di.world_size:
                set_rng_state(ck['rng'][self.di.rank])
            self.config = old
            if self.main:
                removed = self.train_csv.truncate(lambda r: int(r['iter']) <= start_it)
                removed += self.eval_csv.truncate(lambda r: int(r['iter']) <= start_it)
                old.setdefault('resumes', []).append({
                    'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'from_iter': start_it,
                    'code_commit': cfg_now['code_commit'], 'code_dirty': cfg_now['code_dirty'],
                    'code_snapshot_sha256_now': self._snapshot_sha(), 'gpus': cfg_now['gpus'],
                    'dropped_log_rows': removed})
                write_json(cfg_path, old)
        else:
            if self.main:
                os.makedirs(self.save, exist_ok=True)
                # a run killed before its first last.pth restarts from 0: drop the rows of the killed attempt
                for stale in (self.train_csv.path, self.eval_csv.path):
                    if os.path.exists(stale):
                        os.remove(stale)
                cfg_now['code_snapshot'] = 'code_snapshot.zip'
                cfg_now['code_snapshot_sha256'] = code_snapshot(os.path.join(self.save, 'code_snapshot.zip'))
                write_json(cfg_path, cfg_now)
            self.config = cfg_now
        self.config = broadcast_object(self.config, self.di)
        barrier(self.di)
        if self.main:
            self.print_summary(start_it)
        return start_it

    def _snapshot_sha(self):
        tmp = os.path.join(self.save, 'code_snapshot_now.zip')
        try:
            return code_snapshot(tmp)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)

    def print_summary(self, start_it):
        a, c, L = self.a, self.config, self.logger.info
        L('=' * 78)
        L('split %s | ORACLE %s (weight_fn %s v%s) | iters %d | seed %d | split_seed %d' % (
            a.split, a.oracle, c.get('weight_fn'), c.get('weight_fn_version'), a.iters, a.seed, a.split_seed))
        L('images: labeled %d | unlabeled %d | val %d (seen %d / unseen %d)' % (
            c['n_labeled'], c['n_unlabeled'], c['n_val'], c.get('n_val_seen', -1), c.get('n_val_unseen', -1)))
        L('GPUs %d (%s) | batch %s | AMP %s | iter/epoch %d | ramp %d iters | eval every %d' % (
            self.di.world_size, ', '.join(c['gpus']), c['effective_batch'], a.amp, c['iters_per_epoch'],
            c['ramp_iters'], a.eval_every))
        if self.trial:
            L('TRIAL: %d iterations then one evaluation -> %s' % (a.trial_iters, self.save))
        elif self.resumed:
            L('RESUME at iteration %d (%d left)' % (start_it, a.iters - start_it))
        else:
            L('new run -> %s' % self.save)
        L('=' * 78)

    # ------------------------------------------------------------------------------------------
    # per iteration
    # ------------------------------------------------------------------------------------------
    def after_iter(self, it, epoch_f, optimizer, loss_sup, loss_u, lam, ema_a, sums):
        """it = iterations done (1-based). Accumulates; writes train_log.csv every log_every iterations."""
        now = time.time()
        if self._t_last is not None:
            self.iter_times.append(now - self._t_last)
        self._t_last = now
        if self._win is None:
            self._win = {'n': 0, 'sup': 0.0, 'u': 0.0, 'tot': 0.0, 'sums': {}}
        w = self._win
        w['n'] += 1
        w['sup'] += float(loss_sup)
        w['u'] += float(loss_u)
        w['tot'] += float(loss_sup) + lam * float(loss_u)
        for k, v in sums.items():
            w['sums'][k] = w['sums'].get(k, 0.0) + v
        if it % self.a.log_every == 0 or it == self.a.iters or (self.trial and it == self.a.trial_iters):
            keys = sorted(w['sums'])
            vec = torch.tensor([w['sums'][k] for k in keys], dtype=torch.float64, device=self.di.device)
            from mt_oem.engine.dist import all_reduce_sum
            vec = all_reduce_sum(vec, self.di).cpu().tolist()
            s = dict(zip(keys, vec))
            if self.main:
                n_om = max(s.get('n_omega', 0.0), 1.0)
                sw2 = s.get('sum_w2', 0.0)
                recent = self.iter_times[-w['n']:]
                row = {'iter': it, 'epoch': epoch_f, 'lr_backbone': optimizer.param_groups[0]['lr'],
                       'lr_head': optimizer.param_groups[-1]['lr'], 'L_sup': w['sup'] / w['n'],
                       'L_u': w['u'] / w['n'], 'lambda_u': lam, 'L_total': w['tot'] / w['n'], 'ema_a': ema_a,
                       's_per_iter': float(np.mean(recent)) if recent else None,
                       'frac_conf': s.get('sum_m', 0.0) / n_om, 'w_mean': s.get('sum_w', 0.0) / n_om,
                       'kish': (s.get('sum_w', 0.0) ** 2 / (sw2 * n_om)) if sw2 > 0 else 0.0}
                if 'conf_wrong' in s:
                    row['frac_conf_wrong'] = s['conf_wrong'] / n_om
                    row['frac_unconf_right'] = s['unconf_right'] / n_om
                self.train_csv.write(row)
                if it <= self.a.log_every or it % (10 * self.a.log_every) == 0:
                    self.logger.info('[it %d | ep %.2f] L_sup %.4f L_u %.4f (lambda %.3f) frac_conf %.3f w_mean %.3f '
                                     'kish %.3f | %.3f s/it' % (it, epoch_f, row['L_sup'], row['L_u'], lam,
                                                                row['frac_conf'], row['w_mean'], row['kish'],
                                                                row['s_per_iter'] or float('nan')))
            self._win = None

    # ------------------------------------------------------------------------------------------
    # session limit
    # ------------------------------------------------------------------------------------------
    def should_stop(self, it, next_is_eval):
        """Before running iteration it+1: stop if the session would pass MAX_SESSION_HOURS - SAFETY_MIN."""
        stop = self.stop_signal
        a = self.a
        if self.main and not stop and a.max_session_hours > 0 and not self.trial:
            recent = self.iter_times[-50:]
            s_it = float(np.median(recent)) if recent else 0.0
            need = s_it + self.last_ckpt_s + ((self.last_eval_s or 300.0) if next_is_eval else 0.0)
            elapsed = time.time() - self.session_start
            stop = elapsed + need > a.max_session_hours * 3600.0 - a.safety_min * 60.0
            if stop:
                self.logger.info('[session] %.2f h elapsed, next step needs ~%.0f s, limit %.2f h - %d min margin '
                                 '-> save and stop for resume' % (elapsed / 3600.0, need, a.max_session_hours,
                                                                    a.safety_min))
        return any_flag(stop, self.di)

    # ------------------------------------------------------------------------------------------
    # checkpoints
    # ------------------------------------------------------------------------------------------
    def save_last(self, it, student, teacher, optimizer, scaler):
        """Every rank calls (RNG gather); rank 0 writes last.pth atomically + progress.json."""
        from mt_oem.engine.dist import unwrap
        t0 = time.time()
        rngs = all_gather_object(rng_state(), self.di)
        if self.main:
            atomic_torch_save({'student': unwrap(student).state_dict(), 'teacher': teacher.state_dict(),
                               'optimizer': optimizer.state_dict(), 'scaler': scaler.state_dict(), 'iter': it,
                               'eval_mode_state': self.eval_mode_state, 'rng': rngs,
                               'log_window': self._win,   # partial log_every window: rows identical after resume
                               'world_size': self.di.world_size}, os.path.join(self.save, CKPT_LAST))
            write_json(os.path.join(self.save, 'progress.json'), {
                'iter': it, 'iters': self.a.iters, 'finished': False, 'time': time.strftime('%Y-%m-%d %H:%M:%S'),
                'session_hours': (time.time() - self.session_start) / 3600.0})
            self.last_ckpt_s = max(time.time() - t0, 5.0)
            self.logger.info('[ckpt] last.pth at iter %d (%.0f s) | session %.2f h | free disk %.1f GB' % (
                it, self.last_ckpt_s, (time.time() - self.session_start) / 3600.0, disk_free_gb(self.save)))
        barrier(self.di)

    def save_teacher(self, it, teacher):
        """teacher_<it>.pth (state_dict) at every eval. When the saved output gets too big for Kaggle (output_root
        > max_output_gb, default 18 of the 20 GB kept) or the disk is short, keep only the 2k/6k/10k/20k teachers
        in EVERY run directory under output_root, and report it (spec 5)."""
        path = os.path.join(self.save, 'teacher_%d.pth' % it)
        atomic_torch_save(teacher.state_dict(), path)
        root = self.a.output_root or self.save
        used, free = dir_size_gb(root), disk_free_gb(self.save)
        self.logger.info('[disk] teacher_%d.pth saved | output %s = %.1f GB (limit %.0f) | free disk %.1f GB' % (
            it, root, used, self.a.max_output_gb, free))
        if used > self.a.max_output_gb or free < self.a.min_free_gb:
            removed = []
            for dp, dns, fns in os.walk(root):
                for fn in fns:
                    if fn.startswith('teacher_') and fn.endswith('.pth') and fn[8:-4].isdigit():
                        k = int(fn[8:-4])
                        full = os.path.join(dp, fn)
                        if k not in KEEP_TEACHER_ITERS and os.path.abspath(full) != os.path.abspath(path):
                            os.remove(full)
                            removed.append(os.path.relpath(full, root))
            self.logger.info('[disk] WARNING: output %.1f GB > %.0f GB or free %.1f GB < %.1f GB -> kept only teacher '
                             'checkpoints %s; removed %d file(s): %s' % (used, self.a.max_output_gb, free,
                                                                         self.a.min_free_gb, list(KEEP_TEACHER_ITERS),
                                                                         len(removed), removed[:20]))
            write_json(os.path.join(self.save, 'disk_pruning.json'), {
                'iter': it, 'output_gb_before': used, 'free_gb': free, 'kept': list(KEEP_TEACHER_ITERS),
                'removed': removed, 'time': time.strftime('%Y-%m-%d %H:%M:%S')})

    # ------------------------------------------------------------------------------------------
    # evaluation (rank 0)
    # ------------------------------------------------------------------------------------------
    def run_eval(self, student, teacher, valloader, it, seen_cities, vis_ids):
        from mt_oem.engine.evaluate import evaluate
        a = self.a
        dev = self.di.device
        mode = self.eval_mode_state or 'original'
        if dev.type == 'cuda':
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
        t0 = time.time()
        kw = dict(nclass=self.nclass, device=dev, tau=a.tau, window=a.crop_size, amp=a.amp,
                  seen_cities=seen_cities, vis_ids=vis_ids)
        res = None
        try:
            res = evaluate(student, teacher, valloader, mode=mode, **kw)
        except torch.cuda.OutOfMemoryError:
            pass                       # retry OUTSIDE the except block: its traceback still holds GPU tensors
        if res is None:
            self.logger.info('[eval] CUDA OOM in %s mode -> sliding_window (window %d, stride 2/3) for this and all '
                             'later evaluations' % (mode, a.crop_size))
            torch.cuda.empty_cache()
            mode = self.eval_mode_state = 'sliding_window'
            t0 = time.time()
            res = evaluate(student, teacher, valloader, mode=mode, **kw)
        res['eval_time_s'] = self.last_eval_s = time.time() - t0
        if dev.type == 'cuda':
            res['eval_peak_allocated_gb'] = torch.cuda.max_memory_allocated(dev) / 1024 ** 3
            torch.cuda.empty_cache()
        ipe = self.config['iters_per_epoch']
        res['iter'], res['epoch'] = it, it / ipe
        row = {'iter': it, 'epoch': it / ipe, 'eval_mode': mode, 'eval_time_s': res['eval_time_s'],
               'n_val': res['n_images']['all'], 'n_val_seen': res['n_images']['seen'],
               'n_val_unseen': res['n_images']['unseen'],
               'miou_student': res['miou_S_all'], 'miou_teacher': res['miou_T_all'],
               'miou_student_seen': res['miou_S_seen'], 'miou_student_unseen': res['miou_S_unseen'],
               'miou_teacher_seen': res['miou_T_seen'], 'miou_teacher_unseen': res['miou_T_unseen'],
               'zone_conf_right': res['zones']['conf_right'], 'zone_conf_wrong': res['zones']['conf_wrong'],
               'zone_unconf_right': res['zones']['unconf_right'], 'zone_unconf_wrong': res['zones']['unconf_wrong'],
               'pred_max_frac': max(res['pred_dist_student'])}
        for c, vs, vt in zip(self.cls, res['iou_S'], res['iou_T']):
            row['iou_S_%s' % c], row['iou_T_%s' % c] = vs, vt
        self.eval_csv.write(row)
        self.logger.info('[eval it %d | ep %.2f | %s | %.0f s] mIoU student %.2f (seen %.2f / unseen %.2f) | teacher '
                         '%.2f (seen %.2f / unseen %.2f) | teacher zones CR %.3f CW %.3f UR %.3f UW %.3f' % (
                             it, it / ipe, mode, res['eval_time_s'], res['miou_S_all'], res['miou_S_seen'],
                             res['miou_S_unseen'], res['miou_T_all'], res['miou_T_seen'], res['miou_T_unseen'],
                             res['zones']['conf_right'], res['zones']['conf_wrong'], res['zones']['unconf_right'],
                             res['zones']['unconf_wrong']))
        for g in ('seen', 'unseen'):
            if res['n_images'][g] < 10:
                self.logger.info('[eval] WARNING: val group %s has only %d images (< 10)' % (g, res['n_images'][g]))
        try:   # per-image confusion matrices: regroup later (tools/group_miou.py) without a GPU; never fatal
            from mt_oem.engine.evaluate import save_per_image
            os.makedirs(os.path.join(self.save, 'per_image'), exist_ok=True)
            save_per_image(os.path.join(self.save, 'per_image', 'eval_it%06d.npz' % it), res['per_image'],
                           iter=it, mode=mode, tau=a.tau, class_names=self.class_names)
        except Exception as e:  # noqa: BLE001
            self.logger.info('[eval] per-image file failed: %s: %s' % (type(e).__name__, e))
        self.draw(res)
        return res

    def draw(self, res):
        try:
            from mt_oem.viz.panels import save_conf4_panel, save_eval_panel
            os.makedirs(os.path.join(self.save, 'vis'), exist_ok=True)
            head = '%s%s · mt_%s · Iter %d · Epoch %.1f' % ('TRIAL · ' if self.trial else '', self.a.split,
                                                            self.a.oracle, res['iter'], res['epoch'])
            save_eval_panel(res, self.cfg, head, os.path.join(self.save, 'vis', 'eval_it%06d.png' % res['iter']))
            save_conf4_panel(res, self.cfg, head, os.path.join(self.save, 'vis', 'conf4_it%06d.png' % res['iter']))
        except Exception as e:  # noqa: BLE001 - drawing must never stop training
            self.logger.info('[vis] panel failed: %s: %s' % (type(e).__name__, e))
        self.plot()

    def plot(self):
        try:
            from mt_oem.viz.plots import plot_run
            plot_run(self.save, quiet=True)
        except Exception as e:  # noqa: BLE001
            self.logger.info('[plot] failed: %s: %s' % (type(e).__name__, e))

    def check_collapse(self, res):
        frac = max(res['pred_dist_student'])
        if frac > self.a.collapse_frac and not self.trial:
            write_json(os.path.join(self.save, 'STOPPED_collapse.json'), {
                'iter': res['iter'], 'pred_dist_student': res['pred_dist_student'],
                'class_names': self.class_names, 'threshold': self.a.collapse_frac})
            raise StopRun('class collapse: %.1f%% of the val pixels are predicted as one class (> %.0f%%) at iter %d. '
                          'Spec 9: stop and report to Huan, do not tune.' % (100 * frac, 100 * self.a.collapse_frac,
                                                                              res['iter']))

    # ------------------------------------------------------------------------------------------
    # end of run
    # ------------------------------------------------------------------------------------------
    def finish(self, it, student, teacher, res):
        from mt_oem.engine.dist import unwrap
        if self.main:
            torch.save(unwrap(student).state_dict(), os.path.join(self.save, CKPT_FINAL))
            if not os.path.exists(os.path.join(self.save, 'teacher_%d.pth' % it)):   # else teacher_<iters>.pth = final
                torch.save(teacher.state_dict(), os.path.join(self.save, CKPT_FINAL_T))
            rows = self.eval_csv.rows()
            best = max(rows, key=lambda r: float(r['miou_student'])) if rows else None
            c = self.config
            out = {
                'split': self.a.split, 'split_seed': self.a.split_seed, 'oracle': self.a.oracle,
                'iters': self.a.iters, 'seed': self.a.seed, 'iteration': it, 'epoch': it / c['iters_per_epoch'],
                'n_labeled': c['n_labeled'], 'n_unlabeled': c['n_unlabeled'], 'n_val': c['n_val'],
                'n_val_seen': res['n_images']['seen'], 'n_val_unseen': res['n_images']['unseen'],
                'eval_mode': res['mode'], 'main_metric': 'miou_student at the last iteration',
                'miou_student': res['miou_S_all'], 'miou_teacher': res['miou_T_all'],
                'miou_student_seen': res['miou_S_seen'], 'miou_student_unseen': res['miou_S_unseen'],
                'miou_teacher_seen': res['miou_T_seen'], 'miou_teacher_unseen': res['miou_T_unseen'],
                'iou_student': dict(zip(self.class_names, res['iou_S'])),
                'iou_teacher': dict(zip(self.class_names, res['iou_T'])),
                'teacher_zones_val': res['zones'],
                'best_on_val_reference_only': ({'iter': int(best['iter']), 'miou_student': float(best['miou_student'])}
                                               if best else None),
                'labeled_md5': c.get('labeled_md5'), 'unlabeled_md5': c.get('unlabeled_md5'),
                'val_md5': c.get('val_md5'), 'code_commit': c.get('code_commit'),
                'code_snapshot_sha256': c.get('code_snapshot_sha256'),
            }
            write_json(os.path.join(self.save, 'final_eval.json'), out)
            write_json(os.path.join(self.save, 'progress.json'), {'iter': it, 'iters': self.a.iters, 'finished': True,
                                                                  'time': time.strftime('%Y-%m-%d %H:%M:%S')})
            if os.path.exists(os.path.join(self.save, CKPT_LAST)):
                os.remove(os.path.join(self.save, CKPT_LAST))
            self.logger.info('DONE: student mIoU %.2f (main number) | teacher %.2f -> %s' % (
                res['miou_S_all'], res['miou_T_all'], os.path.join(self.save, 'final_eval.json')))
        barrier(self.di)

    def finish_trial(self, res, mem, model_cost):
        a, c = self.a, self.config
        times = self.iter_times
        skip = 20 if len(times) > 20 else 0
        used = times[skip:] or times
        s_med = float(np.median(used)) if used else None
        n_evals = len(set(range(a.eval_every, a.iters + 1, a.eval_every)) | {a.iters})
        hours = (a.iters * s_med + n_evals * res['eval_time_s']) / 3600.0 if s_med else None
        limit = a.max_session_hours if a.max_session_hours > 0 else KAGGLE_SESSION_HOURS
        cities = read_json(c.get('cities_json'), {})
        rep = {
            'split': a.split, 'oracle': a.oracle, 'trial_iters': a.trial_iters,
            'n_train': c.get('n_train'), 'n_labeled': c['n_labeled'], 'n_unlabeled': c['n_unlabeled'],
            'n_val': c['n_val'], 'labeled_md5': c.get('labeled_md5'), 'unlabeled_md5': c.get('unlabeled_md5'),
            'val_md5': c.get('val_md5'),
            'cities': {'seen': cities.get('seen'), 'unseen': cities.get('unseen'),
                       'n_val_seen': cities.get('n_val_seen'), 'n_val_unseen': cities.get('n_val_unseen'),
                       'table': cities.get('table'), 'warnings': cities.get('warnings')},
            'gpus': c['gpus'], 'world_size': self.di.world_size, 'effective_batch': c['effective_batch'],
            'amp': a.amp, 'eval_mode': res['mode'], 'iters_measured': len(used), 'warmup_iters_excluded': skip,
            's_per_iter_median': s_med, 's_per_iter_mean': float(np.mean(used)) if used else None,
            'memory_per_gpu': mem, 'eval_time_s': res['eval_time_s'],
            'eval_peak_allocated_gb': res.get('eval_peak_allocated_gb'),
            'miou_student_sanity': res['miou_S_all'], 'miou_teacher_sanity': res['miou_T_all'],
            'projection': {'iters': a.iters, 'iters_per_epoch': c['iters_per_epoch'],
                           'epochs': a.iters / c['iters_per_epoch'], 'n_evals': n_evals,
                           'formula': 'hours = ITERS * s_per_iter_median + n_evals * eval_time_s',
                           'total_hours': hours, 'session_hours': limit,
                           'kaggle_sessions': max(1, math.ceil(hours / limit)) if hours else None,
                           'four_runs_hours': 4 * hours if hours else None},
            'model_cost_file': 'model_cost.json', 'model_cost_summary': model_cost,
        }
        write_json(os.path.join(self.save, 'trial_report.json'), rep)
        L = self.logger.info
        L('-' * 78)
        L('TRIAL REPORT -> %s' % os.path.join(self.save, 'trial_report.json'))
        L('  images labeled %d | unlabeled %d | val %d | md5 L %s U %s V %s' % (
            rep['n_labeled'], rep['n_unlabeled'], rep['n_val'], rep['labeled_md5'], rep['unlabeled_md5'],
            rep['val_md5']))
        if s_med:
            L('  speed %.3f s/iter (median, %d iters, first %d excluded) | eval %.0f s (%s)' % (
                s_med, len(used), skip, res['eval_time_s'], res['mode']))
            L('  projection: %d iters + %d evals -> %.1f h per run (%d session(s) of %.2f h); 4 runs %.1f h' % (
                a.iters, n_evals, hours, rep['projection']['kaggle_sessions'], limit, 4 * hours))
        for k, m in enumerate(mem):
            if m:
                L('  GPU%d train peak %.2f GB alloc / %.2f GB reserved' % (k, m['train_peak_allocated_gb'],
                                                                          m['train_peak_reserved_gb']))
        L('  mIoU student %.2f / teacher %.2f (sanity only)' % (res['miou_S_all'], res['miou_T_all']))
        L('-' * 78)
