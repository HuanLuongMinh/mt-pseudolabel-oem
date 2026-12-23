"""[new code] Print how to reproduce a run from its config.json (and check the code snapshot).

    python tools/reproduce.py <run_dir>

Prints: the code commit to check out (or the code_snapshot.zip to unpack, with its sha256), and the exact command.
"""
import hashlib
import json
import os
import sys


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def command(c):
    split = c['split'].replace('_', '/')
    cmd = ['bash', 'run_baseline.sh', split, '--oracle', c['oracle'], '--seed', str(c['seed'])]
    if int(c['iters']) != 20000:
        cmd += ['--iters', str(c['iters'])]
    if int(c['eval_every']) != 2000:
        cmd += ['--eval_every', str(c['eval_every'])]
    env = []
    for key, name, default in (('tau', 'TAU', 0.95), ('ema_alpha', 'EMA', 0.99), ('lambda_u', 'LAMBDA_U', 1.0),
                               ('split_seed', 'SPLIT_SEED', 0)):
        if c.get(key) is not None and float(c[key]) != float(default):
            env.append('%s=%s' % (name, c[key]))
    if c.get('trial_iters'):
        cmd = ['bash', 'run_baseline.sh', split, '--trial', '--trial_iters', str(c['trial_iters'])]
    return ' '.join(env + cmd)


def main():
    if len(sys.argv) != 2:
        sys.exit('usage: python tools/reproduce.py <run_dir>')
    run = sys.argv[1]
    with open(os.path.join(run, 'config.json'), encoding='utf-8') as f:
        c = json.load(f)
    print('run          : %s' % run)
    print('code commit  : %s%s' % (c.get('code_commit'), ' (working tree was DIRTY)' if c.get('code_dirty') else ''))
    snap = os.path.join(run, c.get('code_snapshot') or 'code_snapshot.zip')
    if os.path.exists(snap):
        ok = sha256(snap) == c.get('code_snapshot_sha256')
        print('code snapshot: %s (sha256 %s)' % (snap, 'OK' if ok else 'MISMATCH'))
    print('data         : labeled md5 %s | unlabeled md5 %s | val md5 %s' % (
        c.get('labeled_md5'), c.get('unlabeled_md5'), c.get('val_md5')))
    print('environment  : torch %s, CUDA %s, GPUs %s, world size %s' % (c.get('torch'), c.get('cuda'), c.get('gpus'),
                                                                         c.get('world_size')))
    print('reproduce    : git checkout %s   # or unzip the code snapshot' % (c.get('code_commit') or '<commit>'))
    print('               %s' % command(c))
    if c.get('resumes'):
        print('resumed %d time(s): %s' % (len(c['resumes']), [r['from_iter'] for r in c['resumes']]))


if __name__ == '__main__':
    main()
