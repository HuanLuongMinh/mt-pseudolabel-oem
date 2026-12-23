"""Data-leak prevention tests (CPU): split disjointness, probe c unlabeled, confirm.txt refused, design.txt rebuilt
exactly as the offline run, input discovery on fake /kaggle/input trees, multi-session restore, no hidden-GT read.

    python -m pytest -q tests_dawf/test_data_leak.py
"""
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import types

import numpy as np
import pytest
import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
OFFLINE = os.path.abspath(os.path.join(REPO, '..', 'Offline'))
sys.path.insert(0, REPO)

from dawf_tools.make_design import design_lines, make_design  # noqa: E402
from mt_dawf import leakcheck as LC  # noqa: E402
from mt_dawf.probe_data import assert_probe_safe, make_probe_loader, probe_list  # noqa: E402
from mt_oem.data import oem_dataset as od  # noqa: E402


def md5(path):
    return hashlib.md5(open(path, 'rb').read()).hexdigest()


def run(args, **kw):
    env = dict(os.environ, PYTHONIOENCODING='utf-8')
    return subprocess.run([sys.executable] + args, capture_output=True, text=True, cwd=REPO, env=env, **kw)


def parse_kv(stdout):
    out = {}
    for ln in stdout.splitlines():
        if '=' in ln:
            k, v = ln.split('=', 1)
            out[k] = v.strip("'")
    return out


# ---- fixtures --------------------------------------------------------------------------------------------------
@pytest.fixture(scope='module')
def fake(tmp_path_factory):
    """Fake OEM (32 train / 8 val, 256 px) + B-like 1_8 split via B's tools/prepare_oem.py."""
    out = tmp_path_factory.mktemp('dawf_fake')
    r = run([os.path.join(REPO, 'tools', 'tests', 'make_fake_oem.py'), '--out', str(out), '--n_train', '32',
             '--n_val', '8', '--size', '256', '--no_weights'])
    assert r.returncode == 0, r.stderr
    data = os.path.join(str(out), 'oem')
    part_root = os.path.join(str(out), 'partitions', 'oem')
    r = run([os.path.join(REPO, 'tools', 'prepare_oem.py'), '--split', '1_8', '--data_root', data,
             '--part_root', part_root])
    assert r.returncode == 0, r.stdout + r.stderr
    part = [l for l in r.stdout.splitlines() if l.startswith('PART_DIR=')][-1].split('=', 1)[1]
    design, _ = make_design(os.path.join(part, 'unlabeled.txt'), os.path.join(str(out), 'lists'))
    return types.SimpleNamespace(root=str(out), data=data, part=part, part_root=part_root,
                                 lab=os.path.join(part, 'labeled.txt'), unl=os.path.join(part, 'unlabeled.txt'),
                                 val=os.path.join(part_root, 'val.txt'), design=design)


def ns(fake, **kw):
    d = dict(data_root=fake.data, labeled_list=fake.lab, unlabeled_list=fake.unl, val_list=fake.val,
             probe_list=None, expect_counts='4/28/8')
    d.update(kw)
    return types.SimpleNamespace(**d)


def write(path, lines):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write(''.join(l + '\n' for l in lines))
    return path


# ---- disjointness / counts -------------------------------------------------------------------------------------
def test_split_disjoint_and_counts(fake, tmp_path):
    rep = LC.run_leak_checks(ns(fake))
    assert rep['ok'] and rep['counts'] == {'labeled': 4, 'unlabeled': 28, 'val': 8}
    assert all(v == 0 for v in rep['overlaps'].values())
    assert rep['unlabeled_gt_reads_at_start'] == od.UNLABELED_GT_READS['n']
    json.dumps(rep)                                                    # embeddable in config.json
    with pytest.raises(LC.LeakCheckError, match='counts'):
        LC.run_leak_checks(ns(fake), expect=LC.EXPECT_COUNTS)          # real counts 287/2016/384
    with pytest.raises(LC.LeakCheckError, match='counts'):
        LC.run_leak_checks(types.SimpleNamespace(**{k: v for k, v in vars(ns(fake)).items()
                                                    if k != 'expect_counts'}))   # default = real counts
    # an unlabeled image leaking into the labeled list
    bad = write(str(tmp_path / 'labeled.txt'),
                open(fake.lab).read().splitlines() + [open(fake.unl).readline().strip()])
    with pytest.raises(LC.LeakCheckError, match='labeled and unlabeled overlap'):
        LC.run_leak_checks(ns(fake, labeled_list=bad, expect_counts=''))
    # a val image in the unlabeled list
    bad_u = write(str(tmp_path / 'unl.txt'), open(fake.unl).read().splitlines() + [open(fake.val).readline().strip()])
    with pytest.raises(LC.LeakCheckError, match='unlabeled and val overlap'):
        LC.run_leak_checks(ns(fake, unlabeled_list=bad_u, expect_counts=''))
    # same id in train/ and val/ with identical bytes = leak; different bytes = only a name collision (fake data)
    rep = LC.run_leak_checks(ns(fake))
    coll = rep['name_collisions_different_files']
    assert coll and all(v for v in coll.values())
    vname = coll[sorted(coll)[0]][0]
    root2 = str(tmp_path / 'oem2')
    shutil.copytree(fake.data, root2)
    shutil.copy(os.path.join(root2, 'images', 'val', vname), os.path.join(root2, 'images', 'train', vname))
    with pytest.raises(LC.LeakCheckError, match='overlap'):
        LC.run_leak_checks(ns(fake, data_root=root2))


# ---- probe -----------------------------------------------------------------------------------------------------
def test_probe_subset_of_unlabeled(fake, tmp_path):
    p = probe_list(fake.design, n=50, out_dir=str(tmp_path))
    plines = open(p).read().splitlines()
    assert plines == open(fake.design).read().splitlines()[:50]       # fake: design has only 14 lines
    rep = assert_probe_safe(p, fake.unl, fake.lab, fake.val, design_list=fake.design)
    assert rep['n'] == len(plines)
    p3 = probe_list(fake.design, n=3, out_dir=str(tmp_path))
    assert open(p3).read().splitlines() == plines[:3]
    full = LC.run_leak_checks(ns(fake, probe_list=p3, design_list=fake.design))
    assert full['probe']['n'] == 3
    # probe with a labeled image / a val image / not the head of design
    for extra in (open(fake.lab).readline().strip(), open(fake.val).readline().strip()):
        bad = write(str(tmp_path / 'bad_probe.txt'), plines[:3] + [extra])
        with pytest.raises(LC.LeakCheckError):
            assert_probe_safe(bad, fake.unl, fake.lab, fake.val)
        with pytest.raises(LC.LeakCheckError):
            LC.run_leak_checks(ns(fake, probe_list=bad))
    other = sorted(set(open(fake.unl).read().splitlines()) - set(open(fake.design).read().splitlines()))
    bad = write(str(tmp_path / 'bad_probe2.txt'), other[:3])               # confirm-half images
    with pytest.raises(LC.LeakCheckError, match='head of design'):
        assert_probe_safe(bad, fake.unl, fake.lab, fake.val, design_list=fake.design)


def test_confirm_refused(fake, tmp_path):
    conf = write(str(tmp_path / 'confirm.txt'), open(fake.design).read().splitlines()[:3])
    with pytest.raises(LC.LeakCheckError, match='confirm'):
        probe_list(conf, n=3, out_dir=str(tmp_path / 'p'))
    with pytest.raises(LC.LeakCheckError, match='confirm'):
        assert_probe_safe(conf, fake.unl, fake.lab, fake.val)
    with pytest.raises(LC.LeakCheckError, match='confirm'):
        make_probe_loader(fake.data, conf)
    with pytest.raises(LC.LeakCheckError, match='confirm'):
        LC.run_leak_checks(ns(fake, probe_list=conf))
    with pytest.raises(LC.LeakCheckError, match='confirm'):         # any argument pointing to confirm.txt
        LC.run_leak_checks(ns(fake, extra_list='/x/offline_daw/splits/confirm.txt'))
    with pytest.raises(ValueError):
        make_design(conf, str(tmp_path / 'd'))
    assert not os.path.exists(os.path.join(os.path.dirname(fake.design), 'confirm.txt'))   # never written


# ---- design.txt = offline -------------------------------------------------------------------------------------
def _offline_make():
    sys.dont_write_bytecode = True               # do not touch ../Offline (no __pycache__)
    if OFFLINE not in sys.path:
        sys.path.insert(0, OFFLINE)
    try:
        from daw_offline.splits import make_design_confirm
        return make_design_confirm
    except Exception:
        return None


def _rederive(unl):          # independent re-derivation of Offline splits.make_design_confirm (design half)
    lines = [l.rstrip('\r\n') for l in open(unl, encoding='utf-8') if l.strip()]
    perm = np.random.RandomState(0).permutation(len(lines))
    return '\n'.join(lines[i] for i in perm[:len(lines) // 2]) + '\n'


@pytest.mark.parametrize('n', [28, 2016, 2017])
def test_make_design_matches_offline(fake, tmp_path, n):
    if n == 28:
        unl = fake.unl
    else:
        unl = write(str(tmp_path / 'unlabeled.txt'),
                    ['images/train/c_%d.tif label/train/c_%d.tif' % (k, k) for k in range(n)])
    path, m = make_design(unl, str(tmp_path / 'ours'))
    ours = open(path, 'rb').read()
    assert m == hashlib.md5(ours).hexdigest() and len(ours.splitlines()) == n // 2
    assert ours.decode() == _rederive(unl)
    off = _offline_make()
    if off is not None:
        d, c = off(unl, str(tmp_path / 'offline'))
        assert open(d, 'rb').read() == ours
        assert not set(open(c).read().splitlines()) & set(ours.decode().splitlines())
    # idempotent; a different existing design.txt is not overwritten
    assert make_design(unl, str(tmp_path / 'ours'))[1] == m
    write(path, ['x'])
    with pytest.raises(ValueError):
        make_design(unl, str(tmp_path / 'ours'))
    r = run([os.path.join('dawf_tools', 'make_design.py'), '--unlabeled', unl, '--out_dir', str(tmp_path / 'cli')])
    assert r.returncode == 2                                      # md5 != 313a5d98... on fake lists
    r = run([os.path.join('dawf_tools', 'make_design.py'), '--unlabeled', unl, '--out_dir', str(tmp_path / 'cli2'),
             '--allow_md5_mismatch'])
    assert r.returncode == 0 and parse_kv(r.stdout)['DESIGN_MD5'] == m


# ---- find_inputs on fake /kaggle/input trees -------------------------------------------------------------------
def build_input(fake, base, layout='new', with_design=True, with_pth=True):
    """Fake /kaggle/input. layout new: datasets/<owner>/<slug>, notebooks/<owner>/<slug>; old: /kaggle/input/<slug>."""
    nb = (lambda s: os.path.join(base, 'notebooks', 'huanluong', s)) if layout == 'new' else \
        (lambda s: os.path.join(base, s))
    ds = (lambda o, s: os.path.join(base, 'datasets', o, s)) if layout == 'new' else \
        (lambda o, s: os.path.join(base, s))
    data = ds('aletbm', 'global-land-cover-mapping-openearthmap')
    shutil.copytree(fake.data, data)
    if with_pth:
        for d in (ds('someone', 'other-weights'), ds('huanluong', 'model_lab')):
            os.makedirs(d, exist_ok=True)
            open(os.path.join(d, 'resnet101.pth'), 'wb').write(b'x')
    broot = nb('arbiter-baseline2')
    shutil.copytree(fake.part_root, os.path.join(broot, 'partitions', 'oem'))
    info_p = os.path.join(broot, 'partitions', 'oem', '1_8_s0', 'split_info.json')
    info = json.load(open(info_p))
    info['data_root'] = '/kaggle/input/global-land-cover-mapping-openearthmap'   # stale path recorded by B
    json.dump(info, open(info_p, 'w'))
    run_dir = os.path.join(broot, 'exp', 'oem_mt', '1_8_s0', 'mt_none', 'it20000', 'seed0')
    os.makedirs(run_dir)
    open(os.path.join(run_dir, 'train_log.csv'), 'w').write('iter\n')
    json.dump({'labeled_md5': md5(fake.lab), 'unlabeled_md5': md5(fake.unl), 'val_md5': md5(fake.val),
               'oracle': 'none'}, open(os.path.join(run_dir, 'config.json'), 'w'))
    if with_design:
        sp = os.path.join(nb('offline-daw-run'), 'offline_daw', 'splits')
        os.makedirs(sp)
        shutil.copy(fake.design, os.path.join(sp, 'design.txt'))
        write(os.path.join(sp, 'confirm.txt'), ['should never be read'])
    return types.SimpleNamespace(base=base, data=data, broot=broot, run_dir=run_dir)


def find(base, tmp, *extra):
    return run([os.path.join('dawf_tools', 'find_inputs.py'), '--search_root', base,
                '--report', os.path.join(tmp, 'rep.json'), '--design_out', os.path.join(tmp, 'lists')] + list(extra))


@pytest.mark.parametrize('layout', ['new', 'old'])
def test_find_inputs_fake_tree(fake, tmp_path, layout):
    t = build_input(fake, str(tmp_path / 'input'), layout)
    fake_md5 = ['--labeled_md5', md5(fake.lab), '--unlabeled_md5', md5(fake.unl), '--design_md5', md5(fake.design)]
    r = find(t.base, str(tmp_path), *fake_md5)                    # strict mode, md5 of the fake lists
    assert r.returncode == 0, r.stderr
    kv = parse_kv(r.stdout)
    n = lambda p: os.path.normpath(p)  # noqa: E731
    assert n(kv['DATA_ROOT']) == n(t.data)
    assert 'model_lab' in kv['PRETRAINED']
    assert n(kv['B_RUN_DIR']) == n(t.run_dir)
    assert n(kv['B_PART_DIR']) == n(os.path.join(t.broot, 'partitions', 'oem', '1_8_s0'))
    assert n(kv['VAL_LIST']) == n(os.path.join(t.broot, 'partitions', 'oem', 'val.txt'))
    assert kv['DESIGN_SOURCE'] == 'input' and kv['DESIGN_LIST'].endswith('offline_daw/splits/design.txt')
    assert all(kv[k] == '1' for k in ('LABELED_MD5_OK', 'UNLABELED_MD5_OK', 'VAL_MD5_OK', 'DESIGN_MD5_OK'))
    assert json.load(open(kv['INPUTS_REPORT']))['ok'] is True
    # default (real) md5 -> stop (exit 2) with a bilingual message; allowed only with --allow_md5_mismatch
    r = find(t.base, str(tmp_path))
    assert r.returncode == 2 and 'Huan' in r.stderr and 'md5' in r.stderr
    r = find(t.base, str(tmp_path), '--allow_md5_mismatch')
    assert r.returncode == 0, r.stderr
    kv = parse_kv(r.stdout)
    assert kv['LABELED_MD5_OK'] == '0' and kv['VAL_MD5_OK'] == '1'
    assert kv['DESIGN_SOURCE'] == 'rebuilt'             # input design.txt md5 != 313a5d98 -> ignored, rebuilt
    assert open(kv['DESIGN_LIST'], 'rb').read() == open(fake.design, 'rb').read()


def test_find_inputs_missing(fake, tmp_path):
    t = build_input(fake, str(tmp_path / 'input'), with_design=False, with_pth=False)
    r = find(t.base, str(tmp_path), '--allow_md5_mismatch')
    assert r.returncode == 2 and 'resnet101.pth' in r.stderr
    assert json.load(open(str(tmp_path / 'rep.json')))['ok'] is False
    t2 = build_input(fake, str(tmp_path / 'input2'), with_design=False)
    os.remove(os.path.join(t2.broot, 'partitions', 'oem', 'val.txt'))
    r = find(t2.base, str(tmp_path), '--allow_md5_mismatch')
    assert r.returncode == 2 and 'val.txt' in r.stderr
    t3 = build_input(fake, str(tmp_path / 'input3'), with_design=False)
    with open(os.path.join(t3.broot, 'partitions', 'oem', 'val.txt'), 'a') as f:
        f.write('images/val/x.tif label/val/x.tif\n')            # val.txt changed after B recorded its md5
    r = find(t3.base, str(tmp_path), '--labeled_md5', md5(fake.lab), '--unlabeled_md5', md5(fake.unl),
             '--design_md5', md5(fake.design))
    assert r.returncode == 2 and 'val.txt' in r.stderr


# ---- restore_output_dawf ---------------------------------------------------------------------------------------
def fake_run(root, name, it=None, finished=False, cfg=None, sub=('exp', 'oem_mt')):
    d = os.path.join(root, *sub, '1_8_s0', 'mt_' + name, 'it20000', 'seed0')
    os.makedirs(d, exist_ok=True)
    json.dump(cfg or {'labeled_md5': LC.LABELED_MD5, 'unlabeled_md5': LC.UNLABELED_MD5},
              open(os.path.join(d, 'config.json'), 'w'))
    if it is not None:
        json.dump({'iter': it}, open(os.path.join(d, 'progress.json'), 'w'))
        open(os.path.join(d, 'last.pth'), 'wb').write(b'x')
        open(os.path.join(d, 'marker_%d' % it), 'w').write('')
    if finished:
        json.dump({}, open(os.path.join(d, 'final_eval.json'), 'w'))
    return d


def restore(base, work, *extra):
    return run([os.path.join('dawf_tools', 'restore_output_dawf.py'), '--search_root', base, '--work_dir', work]
               + list(extra))


def test_restore_picks_furthest(tmp_path):
    base, work = str(tmp_path / 'input'), str(tmp_path / 'working')
    v1 = os.path.join(base, 'notebooks', 'huanluong', 'dawf-train-v1')
    v2 = os.path.join(base, 'notebooks', 'huanluong', 'dawf-train-v2')
    bnb = os.path.join(base, 'notebooks', 'huanluong', 'arbiter-baseline2')
    fake_run(v1, 'dawf', it=4000)
    fake_run(v2, 'dawf', it=8000)
    fake_run(v1, 'tau080', it=2000, finished=True)
    fake_run(v2, 'tau080', it=6000)
    fake_run(bnb, 'none', it=20000, finished=True)                       # B: never restored
    os.makedirs(os.path.join(v1, 'check'))
    json.dump({'passed': True}, open(os.path.join(v1, 'check', 'check_passed.json'), 'w'))
    fake_run(v2, 'fixed095', it=100, sub=('check', 'exp'))              # check dir without check_passed.json
    json.dump({'stage': 'dawf'}, open(os.path.join(v2, 'session_status.json'), 'w'))
    r = restore(base, work)
    assert r.returncode == 0, r.stdout + r.stderr
    exp = os.path.join(work, 'exp', 'oem_mt', '1_8_s0')
    assert os.path.exists(os.path.join(exp, 'mt_dawf', 'it20000', 'seed0', 'marker_8000'))
    assert os.path.exists(os.path.join(exp, 'mt_tau080', 'it20000', 'seed0', 'final_eval.json'))
    assert not os.path.exists(os.path.join(exp, 'mt_none'))
    assert os.path.exists(os.path.join(work, 'check', 'check_passed.json'))
    assert json.load(open(os.path.join(work, 'session_status.json'))) == {'stage': 'dawf'}
    assert 'mt_none' in r.stdout                                         # reported as skipped
    # second call: local is as far -> kept
    r = restore(base, work)
    assert r.returncode == 0 and 'keep local' in r.stdout
    # split mismatch in a candidate -> exit 2 before copying
    fake_run(os.path.join(base, 'notebooks', 'huanluong', 'dawf-train-v3'), 'dawf', it=9000,
             cfg={'labeled_md5': 'f' * 32, 'unlabeled_md5': LC.UNLABELED_MD5})
    r = restore(base, str(tmp_path / 'w2'))
    assert r.returncode == 2 and 'split' in r.stdout
    assert not os.path.exists(str(tmp_path / 'w2' / 'exp'))
    r = restore(base, str(tmp_path / 'w3'), '--allow_runs', 'dawf,none')
    assert r.returncode == 2


# ---- hidden GT never read on the training path; probe loader does not touch global RNG ------------------------
def test_train_u_never_reads_gt(fake):
    from torch.utils.data import DataLoader
    from mt_oem.data.oem_dataset import EpochSampler, OEMDataset
    snap = LC.gt_reads_snapshot()
    ds_u = OEMDataset(fake.data, 'train_u', fake.unl, crop_size=128, need_gt=False, seed=0)
    LC.assert_train_u_safe(ds_u)
    dl = DataLoader(ds_u, batch_size=2, sampler=EpochSampler(len(ds_u), 2, seed=1), num_workers=0)
    for k, b in enumerate(dl):
        assert 'gt' not in b
        if k == 3:
            break
    assert LC.assert_no_new_gt_reads(snap, 'train_u') == snap
    # oracle dataset would be caught (structurally and by the counter)
    ds_gt = OEMDataset(fake.data, 'train_u', fake.unl, crop_size=128, need_gt=True, seed=0)
    with pytest.raises(LC.LeakCheckError):
        LC.assert_train_u_safe(ds_gt)
    ds_gt[(0, 0)]
    with pytest.raises(LC.LeakCheckError):
        LC.assert_no_new_gt_reads(snap)
    od.UNLABELED_GT_READS['n'] = snap


def test_probe_loader_rng_and_counter(fake, tmp_path):
    p = probe_list(fake.design, n=4, out_dir=str(tmp_path))
    random.seed(5); np.random.seed(5); torch.manual_seed(5)  # noqa: E702
    st = (random.getstate(), np.random.get_state()[1].copy(), torch.get_rng_state().clone())
    snap = LC.gt_reads_snapshot()
    dl = make_probe_loader(fake.data, p)
    ids = [b['id'][0] for b in dl]
    assert ids == LC.list_ids(p)
    assert all(b['img'].shape[0] == 1 for b in make_probe_loader(fake.data, p))
    assert random.getstate() == st[0]
    assert np.array_equal(np.random.get_state()[1], st[1])
    assert torch.equal(torch.get_rng_state(), st[2])
    assert LC.gt_reads_snapshot() == snap            # 'val' mode reads GT but is not counted (documented)
