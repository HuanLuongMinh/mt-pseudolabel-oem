"""One DAWF / fixed iteration without the optimizer (spec section 3; DESIGN section 1).

    (1) labeled crop -> teacher (eval, no_grad, softmax fp32) -> right / wrong moments (fp64) -> all_reduce_sum on
        EVERY rank -> ThresholdState.update (EMA mu, var; t*)           [skipped iff fixed and SHADOW_STATS=0]
    (2) B's ORIGINAL mt_oem.engine.losses.mt_losses with the rule object as weight_fn and tau = tau_host (0.95),
        so m_host / frac_conf keep B's meaning. The rule reads state.t at call time: t* of THIS iteration.
    (3) global (sum_w, n_omega) of this iteration via one small all_reduce on every rank (warnings.log w_mean).
"""
import torch

from mt_oem.engine.dist import all_reduce_sum
from mt_oem.engine.losses import mt_losses
from mt_dawf.labeled_stats import labeled_teacher_moments


def dawf_step(student, teacher, batch_l, batch_u, rule, state, tau_host, amp, device, di, compute_stats,
              reduce_w=True):
    """Returns (loss_sup, loss_u, aux, info).

    info: moments (6 global sums or None), upd (ThresholdState.update result or None), state (snapshot or None),
          thr_used (threshold the rule applied in step 2), w_sum / n_omega (global, this iteration) when reduce_w.
    """
    info = {'moments': None, 'upd': None, 'state': None}
    if compute_stats:
        x_l = batch_l['img'].to(device, non_blocking=True)
        y_l = batch_l['mask'].to(device, non_blocking=True)
        mom, _, _ = labeled_teacher_moments(teacher, x_l, y_l, amp)
        mom = all_reduce_sum(mom, di)                     # sum (n, s1, s2) over GPUs BEFORE any mean/variance
        info['moments'] = [float(v) for v in mom.cpu().tolist()]
        info['upd'] = state.update(info['moments'])
        info['state'] = state.snapshot()
    info['thr_used'] = float(rule.threshold())

    loss_sup, loss_u, aux = mt_losses(student, teacher, batch_l, batch_u, rule, tau_host, amp, device)

    if reduce_w:
        s = aux['sums']
        v = torch.tensor([s['sum_w'], s['n_omega']], dtype=torch.float64, device=device)
        v = all_reduce_sum(v, di).cpu().tolist()
        info['w_sum'], info['n_omega'] = v[0], v[1]
        info['w_mean'] = v[0] / v[1] if v[1] > 0 else float('nan')
    return loss_sup, loss_u, aux, info
