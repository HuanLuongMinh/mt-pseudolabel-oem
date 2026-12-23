"""DawfRunContext: B's RunContext (mt_oem/engine/run_context.py, unchanged) + DAWF bookkeeping (DESIGN section 5).

Differences from B (each overridden method says what it copies):
- train_log.csv: B's columns + n_win, thr_used, t_star, mu/var +/-, n_pos, n_neg, counters, t_outside_mu, and the raw
  window sums n_omega, sum_m, sum_w (to merge 10-iteration windows into B's 50-iteration windows exactly).
  Cadence: every DENSE_EVERY (10) iterations while it <= DENSE_UNTIL (1000), then every log_every (50) like B.
- warnings.log (rank 0, from iteration 1000): streak counters (spec 6), saved in last.pth.
- last.pth: + 'dawf_state' = {'threshold': ThresholdState.state_dict(), 'warnings': streaks}; restored on resume.
- config.json: + DAWF keys, md5 of the 3 notes files, DESIGN.md and B_VENDOR_MANIFEST.json; extra resume keys
  (DAWF_RESUME_KEYS) compared here, B's RESUME_KEYS compared by B's start().
- code_snapshot_dawf.zip next to B's code_snapshot.zip (B's zip does not contain mt_dawf/).
"""
import os
import time
import zipfile

import numpy as np
import torch

from mt_oem.engine import run_context as B
from mt_oem.engine.dist import all_gather_object, all_reduce_sum, barrier, unwrap
from mt_oem.engine.run_context import (CKPT_LAST, ConfigError, CsvLog, RunContext, atomic_torch_save, disk_free_gb,
                                       read_json, rng_state, write_json)
from mt_dawf import VERSION
from mt_dawf.codehash import REPO, code_md5, md5_file, notes_md5

DENSE_EVERY = 10
DENSE_UNTIL = 1000

B_TRAIN_FIELDS = ['iter', 'epoch', 'lr_backbone', 'lr_head', 'L_sup', 'L_u', 'lambda_u', 'L_total', 'ema_a',
                  's_per_iter', 'frac_conf', 'w_mean', 'kish', 'frac_conf_wrong', 'frac_unconf_right']
DAWF_TRAIN_FIELDS = ['n_win', 'thr_used', 't_star', 'mu_pos', 'var_pos', 'mu_neg', 'var_neg', 'n_pos', 'n_neg',
                     'n_delta_le0', 'n_clamped', 'n_skip_pos', 'n_skip_neg', 't_outside_mu',
                     'n_omega', 'sum_m', 'sum_w']

# settings that change the optimisation: a resume with a different value is refused (B's RESUME_KEYS are checked too)
DAWF_RESUME_KEYS = ['weight_rule', 'tau_rule', 'stats_m', 'min_group', 'shadow_stats', 'stats_init_mu',
                    'stats_init_var', 'stats_init_t', 'stats_alpha', 'dawf_version', 'b_vendor_manifest_md5', 'oracle']

# warnings.log rules (spec 6)
WARN_FROM = 1000
WARN_RULES = {
    'tstar_clamped_or_delta_le0': 200,
    'tstar_outside_mu': 200,
    'w_mean_extreme': 500,
}


class WarningTracker(object):
    """Consecutive-iteration streaks; one line when a streak reaches its limit, one when it ends."""

    def __init__(self):
        self.streak = {k: 0 for k in WARN_RULES}
        self.n_warn = {k: 0 for k in WARN_RULES}

    def state_dict(self):
        return {'streak': dict(self.streak), 'n_warn': dict(self.n_warn)}

    def load_state_dict(self, d):
        self.streak.update(d.get('streak', {}))
        self.n_warn.update(d.get('n_warn', {}))

    def step(self, it, flags):
        """flags: rule -> bool for iteration it. Returns the list of messages to write."""
        msgs = []
        if it < WARN_FROM:
            return msgs
        for k, lim in WARN_RULES.items():
            on = bool(flags.get(k))
            if on:
                self.streak[k] += 1
                if self.streak[k] == lim:
                    self.n_warn[k] += 1
                    msgs.append('[it %d] WARNING %s: %d consecutive iterations (limit %d)' % (it, k, lim, lim))
            else:
                if self.streak[k] >= lim:
                    msgs.append('[it %d] end of %s streak after %d iterations' % (it, k, self.streak[k]))
                self.streak[k] = 0
        return msgs


def dawf_snapshot_zip(out_zip):
    with zipfile.ZipFile(out_zip, 'w', zipfile.ZIP_DEFLATED) as z:
        for top in ('mt_dawf', 'dawf_tools', 'tests_dawf', 'run_dawf.sh', 'dryrun_dawf.sh', 'DESIGN.md',
                    'B_VENDOR_MANIFEST.json', 'CODE_COMMIT_B', 'PROVENANCE.md', 'notes'):
            p = os.path.join(REPO, top)
            if os.path.isfile(p):
                z.write(p, top)
            for dp, dns, fns in os.walk(p):
                dns[:] = [d for d in dns if d != '__pycache__']
                for fn in sorted(fns):
                    if fn.endswith(('.py', '.sh', '.md', '.json', '.svg')):
                        full = os.path.join(dp, fn)
                        z.write(full, os.path.relpath(full, REPO))
    return B.file_hash(out_zip, 'sha256')


class DawfRunContext(RunContext):

    def __init__(self, args, cfg, di, logger, state, rule, stats_on):
        super(DawfRunContext, self).__init__(args, cfg, di, logger)
        self.state, self.rule, self.stats_on = state, rule, bool(stats_on)
        self.warn = WarningTracker()
        self.dense_every = int(getattr(args, 'dense_log_every', DENSE_EVERY))
        self.dense_until = int(getattr(args, 'dense_log_until', DENSE_UNTIL))
        # DAWF: extended train_log header (replaces B's CsvLog before start() truncates / removes it)
        self.train_csv = CsvLog(os.path.join(self.save, 'train_log.csv'), B_TRAIN_FIELDS + DAWF_TRAIN_FIELDS)
        self.warn_path = os.path.join(self.save, 'warnings.log')

    # ------------------------------------------------------------------------------------------
    def build_config(self, info):
        c = super(DawfRunContext, self).build_config(info)
        a = self.a
        st = self.state
        nm = notes_md5()
        c.update({
            'weight_fn': a.weight_rule, 'weight_rule': a.weight_rule, 'run_name': a.run_name,
            'tau_rule': a.tau_rule if a.weight_rule == 'fixed' else None,
            'tau_host': a.tau, 'tau_host_note': 'tau (0.95) keeps B meaning: m_host, frac_conf, eval zones',
            'stats_m': a.stats_m, 'min_group': a.min_group, 'shadow_stats': int(a.shadow_stats),
            'stats_on': self.stats_on, 'stats_init_mu': 1.0 / st.nclass, 'stats_init_var': 0.5, 'stats_init_t': 0.95,
            'stats_alpha': st.alpha, 'stats_variance': 'unbiased (n-1) on the all-reduced (n, sum, sum^2)',
            'tstar_form': 'stable root: t = -2C/(B+r) if B>=0 else (-B+r)/(2A), clamp [1/nclass, 1], no eps',
            'diag_every': a.diag_every, 'diag_n': a.diag_n, 'probe_list': a.probe_list or None,
            'probe_list_md5': md5_file(a.probe_list) if a.probe_list else None,
            'dense_log_every': self.dense_every, 'dense_log_until': self.dense_until,
            'dawf_version': VERSION, 'notes_md5': nm,
            'spec_md5': nm['spec'], 'diagram_md5': nm['diagram'], 'example_md5': nm['example'],
            'design_md5': md5_file(os.path.join(REPO, 'DESIGN.md')),
            'b_vendor_manifest_md5': md5_file(os.path.join(REPO, 'B_VENDOR_MANIFEST.json')),
            'code_commit_B': _read(os.path.join(REPO, 'CODE_COMMIT_B')),
            'code_md5_dawf': code_md5(),
        })
        return c

    def start(self, student, teacher, optimizer, scaler, info):
        """DAWF resume keys checked here; then B's start(); then the DAWF state is restored from last.pth."""
        cfg_path = os.path.join(self.save, 'config.json')
        last = os.path.join(self.save, CKPT_LAST)
        if (not self.trial) and os.path.exists(last):
            old = read_json(cfg_path, {})
            now = self.build_config(info)
            diff = [(k, old.get(k), now.get(k)) for k in DAWF_RESUME_KEYS if old.get(k) != now.get(k)]
            if diff:
                raise ConfigError('resume blocked (DAWF keys): configuration differs from %s\n%s\nUse the original '
                                  'settings, or FORCE=1.' % (cfg_path, '\n'.join('  %s: saved=%r now=%r' % d
                                                                                for d in diff)))
        start_it = super(DawfRunContext, self).start(student, teacher, optimizer, scaler, info)
        if self.resumed:
            ck = torch.load(last, map_location='cpu', weights_only=False)
            ds = ck.get('dawf_state')
            if ds is None:
                raise ConfigError('resume blocked: %s has no dawf_state (not written by mt_dawf)' % last)
            self.state.load_state_dict(ds['threshold'])
            self.warn.load_state_dict(ds.get('warnings', {}))
            del ck
            if self.main and os.path.exists(self.warn_path):      # drop warnings written after the checkpoint
                self._truncate_warnings(start_it)
            if self.main:
                self.logger.info('[dawf] state restored at iter %d: %r | warnings %s' % (
                    start_it, self.state, self.warn.streak))
        elif self.main and not self.trial:
            if os.path.exists(self.warn_path):
                os.remove(self.warn_path)
        if self.main and not self.resumed:
            try:
                self.config['code_snapshot_dawf'] = 'code_snapshot_dawf.zip'
                self.config['code_snapshot_dawf_sha256'] = dawf_snapshot_zip(
                    os.path.join(self.save, 'code_snapshot_dawf.zip'))
                write_json(cfg_path, self.config)
            except Exception as e:  # noqa: BLE001
                self.logger.info('[dawf] code snapshot failed: %s' % e)
        barrier(self.di)
        return start_it

    def _truncate_warnings(self, keep_until):
        import re
        with open(self.warn_path, encoding='utf-8') as f:
            lines = f.readlines()
        keep = []
        for ln in lines:
            m = re.search(r'\[it (\d+)\]', ln)
            if m is None or int(m.group(1)) <= keep_until:
                keep.append(ln)
        if len(keep) != len(lines):
            with open(self.warn_path, 'w', encoding='utf-8') as f:
                f.writelines(keep)

    def print_summary(self, start_it):
        super(DawfRunContext, self).print_summary(start_it)
        a = self.a
        self.logger.info('DAWF: WEIGHT_RULE %s%s | host tau %.2f | stats %s (m %.3f, min_group %d) | diag every %d '
                         '(n %d) | %r' % (a.weight_rule, (' TAU %.2f' % a.tau_rule) if a.weight_rule == 'fixed'
                                          else '', a.tau, 'on' if self.stats_on else 'off', a.stats_m, a.min_group,
                                          a.diag_every, a.diag_n, self.state))

    # ------------------------------------------------------------------------------------------
    def log_due(self, it):
        a = self.a
        return ((it <= self.dense_until and it % self.dense_every == 0) or it % a.log_every == 0 or it == a.iters
                or (self.trial and it == a.trial_iters))

    def after_iter(self, it, epoch_f, optimizer, loss_sup, loss_u, lam, ema_a, sums, dinfo=None):
        """Copy of B's after_iter with the DAWF cadence and columns (rank-collective at log points, like B)."""
        dinfo = dinfo or {}
        now = time.time()
        if self._t_last is not None:
            self.iter_times.append(now - self._t_last)
        self._t_last = now
        if self._win is None:
            self._win = {'n': 0, 'sup': 0.0, 'u': 0.0, 'tot': 0.0, 'sums': {}, 'n_pos': 0.0, 'n_neg': 0.0}
        w = self._win
        w['n'] += 1
        w['sup'] += float(loss_sup)
        w['u'] += float(loss_u)
        w['tot'] += float(loss_sup) + lam * float(loss_u)
        for k, v in sums.items():
            w['sums'][k] = w['sums'].get(k, 0.0) + v
        mom = dinfo.get('moments')
        if mom is not None:                           # already global (all-reduced): no second reduce
            w['n_pos'] = w.get('n_pos', 0.0) + mom[0]
            w['n_neg'] = w.get('n_neg', 0.0) + mom[3]

        # DAWF: warnings (every rank tracks identical global values; rank 0 writes)
        if self.stats_on or 'w_mean' in dinfo:
            st = self.state
            flags = {}
            if self.stats_on:
                flags['tstar_clamped_or_delta_le0'] = bool(st.last_clamped) or (st.last_ok is False)
                flags['tstar_outside_mu'] = bool(st.t_outside_mu)
            wm = dinfo.get('w_mean')
            if wm is not None and np.isfinite(wm):
                flags['w_mean_extreme'] = wm > 0.98 or wm < 0.02
            msgs = self.warn.step(it, flags)
            if msgs and self.main:
                tag = '' if self.a.weight_rule == 'dawf' else ' (shadow t*, not used by the fixed rule)'
                with open(self.warn_path, 'a', encoding='utf-8') as f:
                    for m in msgs:
                        line = '%s %s%s | t*=%.4f mu-=%.4f mu+=%.4f w_mean=%s' % (
                            time.strftime('%Y-%m-%d %H:%M:%S'), m, tag if 'tstar' in m else '', st.t, st.mu_neg,
                            st.mu_pos, '%.4f' % wm if wm is not None else 'nan')
                        f.write(line + '\n')
                        self.logger.info('[warnings.log] ' + line)

        if self.log_due(it):
            keys = sorted(w['sums'])
            vec = torch.tensor([w['sums'][k] for k in keys], dtype=torch.float64, device=self.di.device)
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
                # DAWF: extra columns
                row.update({'n_win': w['n'], 'n_omega': s.get('n_omega', 0.0), 'sum_m': s.get('sum_m', 0.0),
                            'sum_w': s.get('sum_w', 0.0), 'thr_used': float(self.rule.threshold())})
                if self.stats_on:
                    st = self.state
                    row.update({'t_star': st.t, 'mu_pos': st.mu_pos, 'var_pos': st.var_pos, 'mu_neg': st.mu_neg,
                                'var_neg': st.var_neg, 'n_pos': w.get('n_pos', 0.0), 'n_neg': w.get('n_neg', 0.0),
                                'n_delta_le0': st.n_delta_le0, 'n_clamped': st.n_clamped,
                                'n_skip_pos': st.n_skip_pos, 'n_skip_neg': st.n_skip_neg,
                                't_outside_mu': st.t_outside_mu})
                self.train_csv.write(row)
                if it <= self.a.log_every or it % (10 * self.a.log_every) == 0:
                    self.logger.info('[it %d | ep %.2f] L_sup %.4f L_u %.4f (lambda %.3f) frac_conf %.3f w_mean %.3f '
                                     'kish %.3f | thr %.4f t* %s | %.3f s/it' % (
                                         it, epoch_f, row['L_sup'], row['L_u'], lam, row['frac_conf'], row['w_mean'],
                                         row['kish'], row['thr_used'],
                                         ('%.4f' % self.state.t) if self.stats_on else '-',
                                         row['s_per_iter'] or float('nan')))
            self._win = None

    # ------------------------------------------------------------------------------------------
    def dawf_state(self):
        return {'threshold': self.state.state_dict(), 'warnings': self.warn.state_dict(), 'version': VERSION}

    def save_last(self, it, student, teacher, optimizer, scaler):
        """Copy of B's save_last + 'dawf_state'."""
        t0 = time.time()
        rngs = all_gather_object(rng_state(), self.di)
        if self.main:
            atomic_torch_save({'student': unwrap(student).state_dict(), 'teacher': teacher.state_dict(),
                               'optimizer': optimizer.state_dict(), 'scaler': scaler.state_dict(), 'iter': it,
                               'eval_mode_state': self.eval_mode_state, 'rng': rngs,
                               'log_window': self._win,
                               'world_size': self.di.world_size,
                               'dawf_state': self.dawf_state()},                       # DAWF
                              os.path.join(self.save, CKPT_LAST))
            write_json(os.path.join(self.save, 'progress.json'), {
                'iter': it, 'iters': self.a.iters, 'finished': False, 'time': time.strftime('%Y-%m-%d %H:%M:%S'),
                'session_hours': (time.time() - self.session_start) / 3600.0, 't_star': self.state.t})
            self.last_ckpt_s = max(time.time() - t0, 5.0)
            self.logger.info('[ckpt] last.pth at iter %d (%.0f s) | session %.2f h | free disk %.1f GB | %r' % (
                it, self.last_ckpt_s, (time.time() - self.session_start) / 3600.0, disk_free_gb(self.save),
                self.state))
        barrier(self.di)

    # ------------------------------------------------------------------------------------------
    def draw(self, res):
        """Copy of B's draw with the run name in the panel title (B writes mt_<oracle> = mt_none)."""
        try:
            from mt_oem.viz.panels import save_conf4_panel, save_eval_panel
            os.makedirs(os.path.join(self.save, 'vis'), exist_ok=True)
            head = '%s%s · mt_%s · Iter %d · Epoch %.1f' % ('TRIAL · ' if self.trial else '', self.a.split,
                                                            self.a.run_name, res['iter'], res['epoch'])
            save_eval_panel(res, self.cfg, head, os.path.join(self.save, 'vis', 'eval_it%06d.png' % res['iter']))
            save_conf4_panel(res, self.cfg, head, os.path.join(self.save, 'vis', 'conf4_it%06d.png' % res['iter']))
        except Exception as e:  # noqa: BLE001 - drawing must never stop training
            self.logger.info('[vis] panel failed: %s: %s' % (type(e).__name__, e))
        self.plot()

    def finish(self, it, student, teacher, res):
        super(DawfRunContext, self).finish(it, student, teacher, res)
        if self.main:
            p = os.path.join(self.save, 'final_eval.json')
            out = read_json(p, {})
            out.update({'weight_rule': self.a.weight_rule, 'run_name': self.a.run_name,
                        'tau_rule': self.a.tau_rule if self.a.weight_rule == 'fixed' else None,
                        'final_threshold_state': self.state.state_dict() if self.stats_on else None,
                        'warnings': self.warn.state_dict(), 'code_md5_dawf': self.config.get('code_md5_dawf')})
            write_json(p, out)
        barrier(self.di)


def _read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None
