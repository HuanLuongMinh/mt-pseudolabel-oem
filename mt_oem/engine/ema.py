"""[new code] EMA teacher (Mean Teacher, Tarvainen & Valpola 2017; formula only, no code taken).

    a_t = min(1 - 1/(t+1), alpha)          t = number of optimizer steps already done (0-based)
    theta' <- a_t * theta' + (1 - a_t) * theta

Design choice (README): the teacher is always in eval() and never runs a forward pass in train mode, so its
BatchNorm running statistics are EMA-ed from the student with the same a_t (integer buffers such as
num_batches_tracked are copied). Parameters follow exactly the formula above.
"""
import copy

import torch


def ema_coeff(t, alpha):
    return min(1.0 - 1.0 / (t + 1.0), alpha)


def make_teacher(student):
    """Deep copy of the (unwrapped, not yet SyncBN-converted) student; eval mode; no gradient."""
    teacher = copy.deepcopy(student)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher


@torch.no_grad()
def ema_update(teacher, student, t, alpha):
    a = ema_coeff(t, alpha)
    for pt, ps in zip(teacher.parameters(), student.parameters()):
        pt.mul_(a).add_(ps.detach().to(pt.dtype), alpha=1.0 - a)
    for bt, bs in zip(teacher.buffers(), student.buffers()):
        if bt.dtype.is_floating_point:
            bt.mul_(a).add_(bs.detach().to(bt.dtype), alpha=1.0 - a)
        else:
            bt.copy_(bs)
    teacher.eval()
    return a
