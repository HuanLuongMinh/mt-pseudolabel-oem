"""T9 - EMA teacher with B's ema_update: theta' = 1, theta = 0.5, t = 1000 -> a = min(1 - 1/1001, 0.99) = 0.99 ->
0.995. The training loop of mt_dawf calls it exactly as B (checked by T12)."""
import inspect

import torch
import torch.nn as nn

from mt_oem.engine.ema import ema_coeff, ema_update

TOL = 1e-6


class One(nn.Module):
    def __init__(self, v):
        super().__init__()
        self.p = nn.Parameter(torch.tensor([v], dtype=torch.float64))
        self.register_buffer('running', torch.tensor([v], dtype=torch.float64))


def test_T09_ema_teacher_value(J):
    T9 = J['T9']
    teacher, student = One(T9['teacher']), One(T9['student'])
    a = ema_update(teacher, student, T9['t'], 0.99)
    assert abs(a - 0.99) < 1e-12 and abs(ema_coeff(T9['t'], 0.99) - 0.99) < 1e-12
    assert abs(teacher.p.item() - T9['new_teacher']) < TOL
    assert abs(teacher.running.item() - T9['new_teacher']) < TOL      # BN-like float buffers EMA-ed with the same a
    assert student.p.item() == T9['student']


def test_T09_train_loop_uses_B_ema_update():
    import mt_dawf.train as T
    src = inspect.getsource(T.run)
    assert T.ema_update is ema_update
    assert 'ema_update(teacher, unwrap(student), it + 1, a.ema)' in src
