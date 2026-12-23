"""Teacher statistics on the labeled crop (spec section 3, step 1.2-1.4; DESIGN section 1).

The teacher sees the SAME weak labeled crop x_l as the student, through B's own teacher_targets (eval(), no_grad,
autocast like B, softmax in float32). Nothing is written into the teacher: eval() mode means BatchNorm uses and
never updates its running statistics, and no_grad means no autograd state.
"""
import torch

from mt_oem.engine.losses import teacher_targets
from mt_dawf.threshold import IGNORE, group_moments


@torch.no_grad()
def labeled_teacher_moments(teacher, x_l, y_l, amp, ignore=IGNORE):
    """-> (moments6 float64 on x_l.device, y_hat, conf). tau of teacher_targets is irrelevant here (m discarded)."""
    y_hat, conf, _ = teacher_targets(teacher, x_l, 0.95, amp)
    return group_moments(conf, y_hat, y_l, ignore), y_hat, conf
