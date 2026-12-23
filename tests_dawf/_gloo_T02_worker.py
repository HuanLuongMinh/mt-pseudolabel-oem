"""Worker of test_T02_gloo_two_processes_dawf_step (one process per rank; env RANK / WORLD_SIZE / MASTER_*)."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [REPO, HERE]

import torch  # noqa: E402

from conftest import load_example_json  # noqa: E402
from _dawf_helpers import LogitsIdentity, TinySeg, labeled_gpu_batch  # noqa: E402
from mt_dawf.labeled_stats import labeled_teacher_moments  # noqa: E402
from mt_dawf.losses import dawf_step  # noqa: E402
from mt_dawf.rules import make_rule  # noqa: E402
from mt_dawf.threshold import ThresholdState  # noqa: E402
from mt_oem.engine.dist import cleanup, init_dist  # noqa: E402


def old_state(J, min_group):
    o = J['old']
    s = ThresholdState(nclass=J['C'], m=J['stats_m'], min_group=min_group)
    s.mu_pos, s.var_pos, s.mu_neg, s.var_neg, s.t = o['mu_pos'], o['var_pos'], o['mu_neg'], o['var_neg'], o['t']
    return s


def main():
    out_dir = sys.argv[1]
    try:
        di = init_dist('cpu', timeout_hours=0.05)       # B's init: gloo for cpu, env:// rendezvous
    except Exception as e:  # noqa: BLE001
        print('GLOO_UNAVAILABLE: %s: %s' % (type(e).__name__, e))
        sys.exit(0)
    J = load_example_json()
    r = di.rank
    torch.manual_seed(0)
    teacher, student = LogitsIdentity(), TinySeg(nclass=J['C'])
    batch_l = labeled_gpu_batch(J, r)                    # 1 x C x 1 x 6: this rank's T1 pixels (+ GT-255 filler)
    local = labeled_teacher_moments(teacher, batch_l['img'], batch_l['mask'], amp=False)[0].tolist()
    # one student forward on cat(labeled, unlabeled) needs equal H, W: 1 x 9 crops (labeled padded with GT 255)
    lab = {'img': torch.cat([batch_l['img'], torch.zeros(1, J['C'], 1, 3)], dim=3),
           'mask': torch.cat([batch_l['mask'], torch.full((1, 1, 3), 255, dtype=torch.long)], dim=2)}
    g = torch.Generator().manual_seed(100 + r)
    batch_u = {'img_w': torch.randn(1, J['C'], 1, 9, generator=g), 'img_s': torch.randn(1, J['C'], 1, 9, generator=g),
               'pad': torch.zeros(1, 1, 9, dtype=torch.bool), 'cutmix': torch.zeros(1, 1, 9),
               'meta': {'id': ['u%d.tif' % r], 'index': torch.arange(1)}}
    state = old_state(J, J['min_group'])
    rule = make_rule('dawf', 0.95, state)
    loss_sup, loss_u, aux, info = dawf_step(student, teacher, lab, batch_u, rule, state, 0.95, False,
                                            torch.device('cpu'), di, True)
    s10 = old_state(J, 10)
    _, _, _, info10 = dawf_step(student, teacher, lab, batch_u, make_rule('dawf', 0.95, s10), s10, 0.95, False,
                                torch.device('cpu'), di, True)
    res = {'rank': r, 'world_size': di.world_size, 'ddp': di.ddp, 'local': local, 'moments': info['moments'],
           'upd': {k: v for k, v in info['upd'].items()}, 'state': info['state'], 'thr_used': info['thr_used'],
           'n_omega': info['n_omega'], 'w_sum': info['w_sum'], 't_min_group_10': s10.t,
           'skip10': [s10.n_skip_pos, s10.n_skip_neg], 'loss_sup': float(loss_sup), 'loss_u': float(loss_u)}
    with open(os.path.join(out_dir, 'rank%d.json' % r), 'w') as f:
        json.dump(res, f)
    cleanup(di)
    print('rank %d OK' % r)


if __name__ == '__main__':
    main()
