"""Restore the DAWF / TAU080 outputs of a previous session of THIS notebook (multi-session resume, spec 5 / 8).

    python dawf_tools/restore_output_dawf.py [--restore_dir auto|none|<dir>] [--search_root /kaggle/input]
        [--work_dir /kaggle/working] [--exp_name oem_mt] [--allow_runs dawf,tau080,fixed095] [--check_rel check]
        [--part_root ''] [--labeled_md5 ..] [--unlabeled_md5 ..] [--val_md5 ..] [--dry_run]

/kaggle/working is wiped between sessions and /kaggle/input is read-only: the previous session's output, added as
input, is copied back into --work_dir.
- run dirs: <root>/exp/<exp_name>/**/config.json whose 'mt_<name>' path component is in --allow_runs
  (mt_dawf, mt_tau080, mt_fixed095). mt_none (B, read-only reference) and any other name are NEVER restored; they
  stay where they are in /kaggle/input. Furthest copy wins: finished (final_eval.json) > larger progress.json
  'iter' (with last.pth); a local copy that is as far or further is never overwritten.
- <root>/<check_rel>/ (stage check: its run dirs + check_passed.json) is restored as one unit, preferring a copy
  with check_passed.json, then the furthest run inside; never replaces a local check dir that has check_passed.json.
- session_status.json: copied (when missing locally) from the root that gave the furthest run.
- split guard (before anything is copied): every candidate run's config.json labeled_md5 / unlabeled_md5 / val_md5
  must equal the expected values (labeled/unlabeled default = md5 of the CCVC 1/8 split; val only if --val_md5
  given) -> otherwise exit 2. Two copies of the same run with different split md5 -> exit 2.
  --part_root (optional): partitions/oem/* of previous outputs restored like B (different list content -> exit 2).
- trial/ and *_old_* directories are skipped; free disk checked (copied size + 2 GB).

Origin: logic copied from B's tools/restore_output.py (mt_oem_arbiter 7772bdbd, Huan's own code; not modified, not
imported). Changes: run-name whitelist (never mt_none), check/ dir + session_status.json, split md5 guard from
config.json.
"""
import argparse
import filecmp
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from mt_dawf.leakcheck import LABELED_MD5, UNLABELED_MD5  # noqa: E402


def fail(msg):
    print('[restore_dawf] ERROR: ' + msg + '\n[restore_dawf] LOI: dung lai va hoi Huan (spec muc 10).', flush=True)
    sys.exit(2)


def read_json(p):
    try:
        with open(p, encoding='utf-8') as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def progress(run_dir):
    """(2, big) finished, (1, iter) resumable, (0, 0) nothing usable.  (= B tools/restore_output.py)"""
    if os.path.exists(os.path.join(run_dir, 'final_eval.json')):
        return (2, 10 ** 6)
    p = os.path.join(run_dir, 'progress.json')
    if os.path.exists(p) and os.path.exists(os.path.join(run_dir, 'last.pth')):
        return (1, int(read_json(p).get('iter', 0)))
    return (0, 0)


def run_dirs(exp_root):
    out = []
    for dirpath, dirnames, filenames in os.walk(exp_root):
        dirnames[:] = sorted(d for d in dirnames if d != 'trial' and '_old_' not in d)
        if 'config.json' in filenames:
            out.append(os.path.relpath(dirpath, exp_root).replace(os.sep, '/'))
            dirnames[:] = []
    return out


def run_name(rel):
    for part in rel.split('/'):
        if part.startswith('mt_'):
            return part[3:]
    return None


def dir_size(path):
    return sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(path) for f in fs)


def check_progress(check_dir):
    """Rank of a check/ copy: (has check_passed.json, best run progress inside)."""
    if not os.path.isdir(check_dir):
        return (0, (0, 0))
    runs = [progress(dp) for dp, _, fs in os.walk(check_dir) if 'config.json' in fs]
    return (int(os.path.exists(os.path.join(check_dir, 'check_passed.json'))), max(runs or [(0, 0)]))


def candidates(a):
    if a.restore_dir == 'none':
        return []
    if a.restore_dir != 'auto':
        if not os.path.isdir(a.restore_dir):
            fail('RESTORE_DIR=%s does not exist' % a.restore_dir)
        return [a.restore_dir]
    roots = []
    if os.path.isdir(a.search_root):
        for dirpath, dirnames, filenames in os.walk(a.search_root):
            depth = dirpath[len(a.search_root):].count(os.sep)
            if os.path.isdir(os.path.join(dirpath, 'exp', a.exp_name)) or \
                    os.path.isdir(os.path.join(dirpath, a.check_rel)) or 'session_status.json' in filenames:
                roots.append(dirpath)
                dirnames[:] = []
            elif depth >= 4:
                dirnames[:] = []
            else:
                dirnames[:] = sorted(d for d in dirnames if d not in ('images', 'label'))
    work = os.path.abspath(a.work_dir)
    # never restore from a dry run output (dryrun_dawf.sh writes only below a 'dryrun' directory)
    roots = [r for r in roots if not any('dryrun' in part for part in os.path.normpath(r).split(os.sep))]
    return [r for r in roots if os.path.abspath(r) != work]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--restore_dir', default='auto')
    p.add_argument('--search_root', default='/kaggle/input')
    p.add_argument('--work_dir', default='/kaggle/working')
    p.add_argument('--exp_name', default='oem_mt')
    p.add_argument('--allow_runs', default='dawf,tau080,fixed095')
    p.add_argument('--check_rel', default='check')
    p.add_argument('--part_root', default='', help='e.g. /kaggle/working/partitions/oem (empty: not restored)')
    p.add_argument('--labeled_md5', default=LABELED_MD5)
    p.add_argument('--unlabeled_md5', default=UNLABELED_MD5)
    p.add_argument('--val_md5', default='')
    p.add_argument('--dry_run', action='store_true')
    a = p.parse_args()
    allow = {x.strip() for x in a.allow_runs.split(',') if x.strip()}
    if 'none' in allow:
        fail('mt_none is B (read-only reference) and can never be restored')
    out_root = os.path.join(a.work_dir, 'exp', a.exp_name)

    roots = candidates(a)
    if not roots:
        print('[restore_dawf] nothing to restore (RESTORE_DIR=%s)' % a.restore_dir)
        return
    print('[restore_dawf] previous outputs found: %s' % roots)
    expect = {'labeled_md5': a.labeled_md5, 'unlabeled_md5': a.unlabeled_md5, 'val_md5': a.val_md5}

    # ---- runs: whitelist + split guard, then the furthest copy of each run
    best, seen_md5, skipped = {}, {}, []
    for r in roots:
        src_exp = os.path.join(r, 'exp', a.exp_name)
        if not os.path.isdir(src_exp):
            continue
        for rel in run_dirs(src_exp):
            name = run_name(rel)
            if name not in allow:
                skipped.append('%s (%s)' % (rel, r))
                continue
            src = os.path.join(src_exp, rel)
            cfg = read_json(os.path.join(src, 'config.json'))
            for k, v in expect.items():
                if v and cfg.get(k) and cfg[k] != v:
                    fail('%s in %s: %s = %s, expected %s (split differs; not restoring)' % (rel, r, k, cfg[k], v))
            sig = tuple(cfg.get(k) for k in expect)
            if rel in seen_md5 and seen_md5[rel] != sig:
                fail('two copies of %s were trained on different splits: %s vs %s' % (rel, seen_md5[rel], sig))
            seen_md5[rel] = sig
            pr = progress(src)
            if pr[0] > 0 and (rel not in best or pr > best[rel][0]):
                best[rel] = (pr, src, r)
    for s in skipped:
        print('[restore_dawf] skip (not a DAWF/TAU080 run, e.g. B mt_none stays read-only in input): %s' % s)

    # ---- partitions (optional, like B)
    part_jobs = []
    if a.part_root:
        for r in roots:
            src_part = os.path.join(r, 'partitions', 'oem')
            if not os.path.isdir(src_part):
                continue
            for name in sorted(os.listdir(src_part)):
                src, dst = os.path.join(src_part, name), os.path.join(a.part_root, name)
                if os.path.isdir(src):
                    if os.path.isdir(dst):
                        for f in ('labeled.txt', 'unlabeled.txt'):
                            if os.path.exists(os.path.join(src, f)) and os.path.exists(os.path.join(dst, f)) and \
                                    not filecmp.cmp(os.path.join(src, f), os.path.join(dst, f), shallow=False):
                                fail('partition %s/%s differs between %s and the local copy' % (name, f, r))
                    elif (src, dst) not in [(s, d) for s, d in part_jobs]:
                        part_jobs.append((src, dst))
                elif name == 'val.txt' and os.path.exists(dst) and not filecmp.cmp(src, dst, shallow=False):
                    fail('val.txt differs between %s and the local copy' % r)
                elif not os.path.exists(dst) and (src, dst) not in part_jobs:
                    part_jobs.append((src, dst))

    run_jobs = []
    for rel, (pr, src, r) in sorted(best.items()):
        dst = os.path.join(out_root, rel)
        local = progress(dst) if os.path.isdir(dst) else (0, 0)
        if pr > local:
            run_jobs.append((rel, pr, src, dst, r))
        else:
            print('[restore_dawf] keep local %s (local %s >= source %s)' % (rel, local, pr))

    # ---- check/ as one unit
    check_job = None
    local_check = os.path.join(a.work_dir, a.check_rel)
    lrank = check_progress(local_check)
    cands = [(check_progress(os.path.join(r, a.check_rel)), os.path.join(r, a.check_rel)) for r in roots
             if os.path.isdir(os.path.join(r, a.check_rel))]
    cbest = max(cands, key=lambda x: x[0]) if cands else None
    if cbest and cbest[0] > lrank and not lrank[0]:
        check_job = (cbest[1], local_check, cbest[0])

    # ---- session_status.json from the root that gave the furthest run
    status_job = None
    local_status = os.path.join(a.work_dir, 'session_status.json')
    if not os.path.exists(local_status):
        order = [j[4] for j in sorted(run_jobs, key=lambda j: j[1], reverse=True)] + roots
        for r in order:
            if os.path.isfile(os.path.join(r, 'session_status.json')):
                status_job = (os.path.join(r, 'session_status.json'), local_status)
                break

    need = sum(dir_size(s) if os.path.isdir(s) else os.path.getsize(s) for s, _ in part_jobs) + \
        sum(dir_size(j[2]) for j in run_jobs) + (dir_size(check_job[0]) if check_job else 0)
    os.makedirs(a.work_dir, exist_ok=True)
    free = shutil.disk_usage(a.work_dir).free
    if need + 2 * 1024 ** 3 > free:
        fail('not enough disk: need %.1f GB (+2 GB margin), free %.1f GB' % (need / 1024 ** 3, free / 1024 ** 3))
    if a.dry_run:
        print('[restore_dawf] dry run: would restore runs %s, check %s, status %s'
              % ([j[0] for j in run_jobs], check_job[0] if check_job else None, status_job[0] if status_job else None))
        return

    for src, dst in part_jobs:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.isdir(src):
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)
        print('[restore_dawf] partition %s <- %s' % (os.path.basename(dst), src))
    for rel, pr, src, dst, _ in run_jobs:
        if os.path.isdir(dst):
            shutil.rmtree(dst)
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns('trial', '*.tmp'))
        state = 'finished' if pr[0] == 2 else '%d iterations done' % pr[1]
        print('[restore_dawf] run %s <- %s (%s)' % (rel, src, state))
    if check_job:
        if os.path.isdir(check_job[1]):
            shutil.rmtree(check_job[1])
        shutil.copytree(check_job[0], check_job[1], ignore=shutil.ignore_patterns('*.tmp'))
        print('[restore_dawf] check dir <- %s (check_passed.json: %s)' % (check_job[0], bool(check_job[2][0])))
    if status_job:
        shutil.copy2(*status_job)
        print('[restore_dawf] session_status.json <- %s' % status_job[0])
    print('[restore_dawf] done: %d run(s), check %s, %.2f GB copied'
          % (len(run_jobs), 'restored' if check_job else 'not restored', need / 1024 ** 3))


if __name__ == '__main__':
    main()
