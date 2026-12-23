"""T2 - pool (n, sum k, sum k^2) over GPUs BEFORE mean / unbiased variance; n < MIN_GROUP after pooling -> skip.
Includes a real 2-process gloo run through mt_dawf.losses.dawf_step (B's all_reduce_sum)."""
import json
import os
import socket
import subprocess
import sys

import pytest
import torch

from _dawf_helpers import LogitsIdentity, labeled_gpu_batch
from conftest import REPO, sub_env
from mt_dawf.labeled_stats import labeled_teacher_moments
from mt_dawf.threshold import ThresholdState, moments_to_stats

TOL = 1e-6
WRONG_PER_GPU_AVG = 0.004717     # notes: "Sai thuong gap ... -> 0,004717 (sai)" (the value a buggy pooling gives)


def _old_state(J, min_group):
    o = J['old']
    s = ThresholdState(nclass=J['C'], m=J['stats_m'], min_group=min_group)
    s.mu_pos, s.var_pos, s.mu_neg, s.var_neg, s.t = o['mu_pos'], o['var_pos'], o['mu_neg'], o['var_neg'], o['t']
    return s


def _local_moments(J):
    t = LogitsIdentity()
    out = []
    for g in (0, 1):
        b = labeled_gpu_batch(J, g)
        out.append(labeled_teacher_moments(t, b['img'], b['mask'], amp=False)[0])
    return out


def test_T02_pooled_moments_then_variance(J):
    m0, m1 = _local_moments(J)
    mom = m0 + m1
    mp, vp = moments_to_stats(*mom[:3].tolist())
    mn, vn = moments_to_stats(*mom[3:].tolist())
    e = J['T1_T2']
    assert abs(mp - e['mu_pos']) < TOL and abs(vp - e['var_pos']) < TOL
    assert abs(mn - e['mu_neg']) < TOL and abs(vn - e['var_neg']) < TOL
    # NOT the per-GPU route: GPU 1 has a single wrong pixel (variance undefined) and the average is wrong
    assert moments_to_stats(*m1[3:].tolist()) is None
    assert abs(vn - WRONG_PER_GPU_AVG) > 1e-4


def test_T02_min_group_10_skips_both_groups(J):
    m0, m1 = _local_moments(J)
    s = _old_state(J, 10)
    before = (s.mu_pos, s.var_pos, s.mu_neg, s.var_neg)
    s.update(m0 + m1)
    assert (s.mu_pos, s.var_pos, s.mu_neg, s.var_neg) == before
    assert abs(s.t - J['T1_T2']['t_if_min_group_10']) < 1e-9
    assert s.n_skip_pos == 1 and s.n_skip_neg == 1
    assert s.last_n_pos == 6 and s.last_n_neg == 3


def test_T02_min_group_applies_after_pooling(J):
    """n+ = 3 on each GPU, 6 pooled: MIN_GROUP=5 must use the pooled count (group updated), not the local one."""
    m0, m1 = _local_moments(J)
    s = _old_state(J, 5)
    s.update(m0 + m1)
    assert s.n_skip_pos == 0 and s.n_skip_neg == 1
    assert abs(s.mu_pos - J['T3']['mu_pos']) < TOL and abs(s.var_pos - J['T3']['var_pos']) < TOL


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def test_T02_gloo_two_processes_dawf_step(J, tmp_path):
    import torch.distributed as dist
    if not (dist.is_available() and dist.is_gloo_available()):
        print('SKIP T02 gloo: torch.distributed / gloo not available in this torch build')
        pytest.skip('gloo not available')
    port = _free_port()
    worker = os.path.join(REPO, 'tests_dawf', '_gloo_T02_worker.py')
    procs = []
    for r in (0, 1):
        env = sub_env(MASTER_ADDR='127.0.0.1', MASTER_PORT=port, RANK=r, LOCAL_RANK=r, WORLD_SIZE=2, USE_LIBUV=0,
                      OMP_NUM_THREADS=1)
        procs.append(subprocess.Popen([sys.executable, worker, str(tmp_path)], cwd=REPO, env=env,
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                      encoding='utf-8', errors='replace'))
    outs = []
    for p in procs:
        try:
            outs.append(p.communicate(timeout=300)[0])
        except subprocess.TimeoutExpired:
            p.kill()
            outs.append(p.communicate()[0])
    txt = '\n'.join('--- rank %d (rc %s) ---\n%s' % (i, p.returncode, o[-3000:]) for i, (p, o) in
                    enumerate(zip(procs, outs)))
    if any('GLOO_UNAVAILABLE' in o for o in outs):
        print('SKIP T02 gloo: process group could not be created\n' + txt)
        pytest.skip('gloo process group unavailable')
    assert all(p.returncode == 0 for p in procs), txt
    res = [json.load(open(os.path.join(str(tmp_path), 'rank%d.json' % r))) for r in (0, 1)]
    e = J['T1_T2']
    for r, d in enumerate(res):
        assert d['world_size'] == 2 and d['ddp'] is True
        # each rank had only ITS pixels, the global moments are the pooled ones on BOTH ranks
        assert d['local'][0] == len(e['kpos'][r]) and d['local'][3] == len(e['kneg'][r])
        mom = d['moments']
        assert mom[0] == 6 and mom[3] == 3, mom
        mp, vp = moments_to_stats(*mom[:3])
        mn, vn = moments_to_stats(*mom[3:])
        assert abs(mp - e['mu_pos']) < TOL and abs(vp - e['var_pos']) < TOL, (r, mp, vp)
        assert abs(mn - e['mu_neg']) < TOL and abs(vn - e['var_neg']) < TOL, (r, mn, vn)
        assert abs(d['upd']['mu_hat_pos'] - e['mu_pos']) < TOL and abs(d['upd']['var_hat_neg'] - e['var_neg']) < TOL
        # EMA (T3) and t* (T4) on every rank, identical
        for k in ('mu_pos', 'var_pos', 'mu_neg', 'var_neg'):
            assert abs(d['state'][k] - J['T3'][k]) < TOL, (r, k)
        assert abs(d['state']['t'] - J['T4']['t']) < TOL, (r, d['state']['t'])
        assert abs(d['thr_used'] - d['state']['t']) == 0.0           # rule used t* of THIS iteration
        # MIN_GROUP=10 on the pooled counts: t stays the old t
        assert abs(d['t_min_group_10'] - e['t_if_min_group_10']) < 1e-9
        assert d['skip10'] == [1, 1]
    assert res[0]['state'] == res[1]['state'] and res[0]['moments'] == res[1]['moments']
    assert res[0]['n_omega'] == res[1]['n_omega'] == 2 * 9.0
