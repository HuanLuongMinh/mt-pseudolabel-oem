"""Shared fixtures of the DAWF CPU tests (tests_dawf/).

- `J`         : the answer JSON block at the end of notes/MT_R101_DAWF_train-vi-du-nho.md (parsed, never re-typed).
- `dawf_fake` : fake OEM data (B's tools/tests/make_fake_oem.py, 128 px) + 1_8 split (B's prepare_oem.py) +
                design.txt / probe list / cities, built ONCE per session; `train_cmd()` builds the CLI of
                mt_dawf.train or B's mt_oem.engine.train on it (CPU, crop 64, small R50 to keep the runtime low).
The fixtures of test_data_leak.py (`fake`, module scope) and test_viz.py are independent and untouched.
"""
import csv
import json
import os
import re
import subprocess
import sys
import types

import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

EXAMPLE = os.path.join(REPO, 'notes', 'MT_R101_DAWF_train-vi-du-nho.md')


def load_example_json():
    with open(EXAMPLE, encoding='utf-8') as f:
        txt = f.read()
    blocks = re.findall(r'```json\s*\n(.*?)```', txt, re.S)
    assert blocks, 'no ```json block in %s' % EXAMPLE
    return json.loads(blocks[-1])


@pytest.fixture(scope='session')
def J():
    return load_example_json()


def sub_env(**extra):
    env = dict(os.environ)
    env.update({'PYTHONIOENCODING': 'utf-8', 'PYTHONPATH': REPO + os.pathsep + env.get('PYTHONPATH', ''),
                'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': env.get('OMP_NUM_THREADS', '4'),
                'MKL_NUM_THREADS': env.get('MKL_NUM_THREADS', '4')})
    for k in ('WORLD_SIZE', 'RANK', 'LOCAL_RANK', 'MASTER_ADDR', 'MASTER_PORT'):
        env.pop(k, None)
    env.update({k: str(v) for k, v in extra.items()})
    return env


def run_py(args, **kw):
    return subprocess.run([sys.executable] + list(args), capture_output=True, text=True, cwd=REPO, env=sub_env(),
                          encoding='utf-8', errors='replace', **kw)


def read_csv(path):
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def read_status(save):
    p = os.path.join(save, 'run_status.json')
    if not os.path.exists(p):
        return None
    with open(p, encoding='utf-8') as f:
        return json.load(f)


@pytest.fixture(scope='session')
def dawf_fake(tmp_path_factory):
    out = str(tmp_path_factory.mktemp('dawf_fake_train'))
    r = run_py([os.path.join(REPO, 'tools', 'tests', 'make_fake_oem.py'), '--out', out, '--n_train', '32',
                '--n_val', '4', '--size', '128', '--no_weights'])
    assert r.returncode == 0, r.stdout + r.stderr
    data = os.path.join(out, 'oem')
    part_root = os.path.join(out, 'partitions', 'oem')
    r = run_py([os.path.join(REPO, 'tools', 'prepare_oem.py'), '--split', '1_8', '--data_root', data,
                '--part_root', part_root])
    assert r.returncode == 0, r.stdout + r.stderr
    part = [l for l in r.stdout.splitlines() if l.startswith('PART_DIR=')][-1].split('=', 1)[1].strip()
    lists = os.path.join(out, 'lists')
    r = run_py([os.path.join(REPO, 'dawf_tools', 'make_design.py'), '--unlabeled', os.path.join(part, 'unlabeled.txt'),
                '--out_dir', lists, '--allow_md5_mismatch'])
    assert r.returncode == 0, r.stdout + r.stderr
    m = re.findall(r'^DESIGN_LIST=(.*)$', r.stdout, re.M)
    design = m[-1].strip() if m else os.path.join(lists, 'design.txt')
    assert os.path.isfile(design), r.stdout
    cities = os.path.join(lists, 'cities_1_8.json')
    r = run_py(['-m', 'mt_oem.data.cities', '--part_dir', part, '--val_list', os.path.join(part_root, 'val.txt'),
                '--out', cities])
    assert r.returncode == 0, r.stdout + r.stderr
    r = run_py(['-c', 'import sys; from mt_dawf.probe_data import probe_list; '
                      'print(probe_list(sys.argv[1], int(sys.argv[2]), sys.argv[3]))', design, '3', lists])
    assert r.returncode == 0, r.stdout + r.stderr
    probe = r.stdout.strip().splitlines()[-1]

    ns = types.SimpleNamespace(root=out, data=data, part=part, lab=os.path.join(part, 'labeled.txt'),
                               unl=os.path.join(part, 'unlabeled.txt'), val=os.path.join(part_root, 'val.txt'),
                               split_info=os.path.join(part, 'split_info.json'), cities=cities, design=design,
                               probe=probe)

    def train_cmd(save, module='mt_dawf.train', iters=6, extra=()):
        """CLI of one CPU run. B flags shared by both modules; DAWF flags only for mt_dawf.train via `extra`."""
        args = ['-m', module, '--config', 'configs/oem.yaml', '--data_root', ns.data,
                '--labeled_list', ns.lab, '--unlabeled_list', ns.unl, '--val_list', ns.val,
                '--split_info', ns.split_info, '--cities_json', ns.cities, '--save_path', save,
                '--split', '1_8', '--split_seed', '0', '--oracle', 'none', '--iters', str(iters),
                '--eval_every', '100000', '--ckpt_every', '100000', '--seed', '0', '--tau', '0.95',
                '--batch_size', '2', '--crop_size', '64', '--num_workers', '0', '--device', 'cpu',
                '--arch', 'deeplabv3plus_r50', '--pretrained', '', '--max_session_hours', '0',
                '--log_every', '1', '--collapse_frac', '1.01', '--cost_sizes', '64', '--vis_num', '0']
        if module == 'mt_dawf.train':
            args += ['--expect_counts', '', '--design_list', ns.design]
        return args + list(extra)

    def run_train(save, module='mt_dawf.train', iters=6, extra=(), timeout=1200):
        os.makedirs(save, exist_ok=True)
        r = subprocess.run([sys.executable] + train_cmd(save, module, iters, extra), capture_output=True, text=True,
                           cwd=REPO, env=sub_env(), encoding='utf-8', errors='replace', timeout=timeout)
        st = read_status(save)
        r.status = st
        r.code = st['code'] if st else None
        return r

    ns.train_cmd = train_cmd
    ns.run_train = run_train
    return ns


@pytest.fixture(scope='session')
def run_cache():
    """Session cache of finished CPU runs (several tests reuse the same run)."""
    return {}


# ---------------------------------------------------------------------------------------------------------------
# CPU training runs shared by T10 (isolation), T11 (resume), T12 (regression vs B). Started together, 4 at a time.
# ---------------------------------------------------------------------------------------------------------------
T12_ITERS = 20          # spec 7: >= 20 steps (iterations/epoch = 14 on the fake split -> crosses an epoch)
T10_ITERS = 10
RESUME_AT = 5


def _run_specs(probe):
    fixed = lambda tau, shadow: ['--weight_rule', 'fixed', '--tau_rule', str(tau), '--shadow_stats', str(shadow),  # noqa: E731
                                 '--diag_every', '0']
    dawf_nodiag = ['--weight_rule', 'dawf', '--diag_every', '0']
    return {
        # T12: B (vendored mt_oem.engine.train, commit 7772bdbd) vs mt_dawf fixed, host tau = rule tau
        'B_tau095': dict(module='mt_oem.engine.train', iters=T12_ITERS, extra=[]),
        'F_tau095_s1': dict(iters=T12_ITERS, extra=fixed(0.95, 1)),
        'B_tau020': dict(module='mt_oem.engine.train', iters=T12_ITERS, extra=['--tau', '0.2']),
        'F_tau020_s1': dict(iters=T12_ITERS, extra=['--tau', '0.2'] + fixed(0.2, 1)),
        # T10: shadow statistics off (same as s1 otherwise)
        'F_tau020_s0': dict(iters=T12_ITERS, extra=['--tau', '0.2'] + fixed(0.2, 0)),
        # T10: diagnostics on / off; T11: straight run
        'D_nodiag': dict(iters=T10_ITERS, extra=dawf_nodiag),
        'D_diag': dict(iters=T10_ITERS, extra=['--weight_rule', 'dawf', '--diag_every', '4', '--probe_list', probe]),
        # T11: stop at RESUME_AT, then the SAME command again (resumes from last.pth)
        'D_resume': dict(iters=T10_ITERS, extra=dawf_nodiag, resume_at=RESUME_AT),
    }


@pytest.fixture(scope='session')
def train_runs(dawf_fake, tmp_path_factory):
    from concurrent.futures import ThreadPoolExecutor
    base = str(tmp_path_factory.mktemp('train_runs'))
    specs = _run_specs(dawf_fake.probe)

    def job(name):
        sp = specs[name]
        save = os.path.join(base, name)
        module = sp.get('module', 'mt_dawf.train')
        res = {'name': name, 'save': save, 'module': module, 'phases': []}
        if sp.get('resume_at'):
            r1 = dawf_fake.run_train(save, module, sp['iters'], sp['extra'] + ['--stop_after_iters',
                                                                                  str(sp['resume_at'])])
            res['phases'].append(r1)
        r = dawf_fake.run_train(save, module, sp['iters'], sp['extra'])
        res['phases'].append(r)
        res['code'] = r.code
        res['out'] = '\n'.join('--- phase %d (status %s) ---\nSTDOUT:\n%s\nSTDERR:\n%s' % (
            i, p.status, p.stdout[-4000:], p.stderr[-4000:]) for i, p in enumerate(res['phases']))
        return res

    old = os.environ.get('OMP_NUM_THREADS')
    os.environ['OMP_NUM_THREADS'] = os.environ['MKL_NUM_THREADS'] = '3'
    try:
        with ThreadPoolExecutor(max_workers=4) as ex:
            results = dict(zip(specs, ex.map(job, list(specs))))
    finally:
        if old is None:
            os.environ.pop('OMP_NUM_THREADS', None)
            os.environ.pop('MKL_NUM_THREADS', None)
        else:
            os.environ['OMP_NUM_THREADS'] = os.environ['MKL_NUM_THREADS'] = old
    return results


def finished(run):
    """Assert a run of train_runs finished (code 0) with its log; return its save dir."""
    assert run['code'] == 0, 'run %s did not finish (code %s)\n%s' % (run['name'], run['code'], run['out'])
    return run['save']


def load_ckpt(path):
    import torch
    return torch.load(path, map_location='cpu', weights_only=False)


def state_dicts_equal(a, b):
    """-> list of keys that differ (bitwise) between two state dicts (or nested 'student' dicts)."""
    import torch
    bad = []
    if set(a) != set(b):
        return ['<keys differ>']
    for k in a:
        x, y = a[k], b[k]
        if isinstance(x, torch.Tensor):
            if x.shape != y.shape or not torch.equal(x, y):
                bad.append(k)
    return bad
