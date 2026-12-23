"""T6 - CutMix with B's mix_by_box: the same box on y_hat, kappa and padding. Batch [U1, U2]; B mixes inside the
batch with flip(0), so sample 0 (U1) takes its box (column 0) from sample 1 (U2)."""
import torch

from _dawf_helpers import LogitsIdentity, unlabeled_example_batch, labeled_example_batch
from mt_oem.engine.losses import mix_by_box, mt_losses
from mt_dawf.rules import make_rule

TOL = 1e-6


def _tensors(J):
    T6 = J['T6']
    y = torch.tensor([T6['U1_y'], T6['U2_y']])
    k = torch.tensor([T6['U1_k'], T6['U2_k']], dtype=torch.float32)
    pad = torch.zeros(2, 3, 3, dtype=torch.bool)
    pad[0] = torch.tensor(T6['U1_pad']).bool()
    box = torch.zeros(2, 3, 3)
    assert T6['box_from_U2'] == 'column 0'
    box[0, :, 0] = 1
    return y, k, pad, box


def test_T06_mix_by_box_example(J):
    T6 = J['T6']
    y, k, pad, box = _tensors(J)
    ym, km, pm = mix_by_box(y, box), mix_by_box(k, box), mix_by_box(pad, box)
    assert ym[0].tolist() == T6['mix_y']
    assert (km[0] - torch.tensor(T6['mix_k'])).abs().max().item() < TOL
    assert pm[0].int().tolist() == T6['U1_pad']        # U2's column 0 is not padding; U1 (2,2) stays padding
    assert int((~pm[0]).sum()) == J['T8']['omega']
    assert ym.dtype == torch.long and pm.dtype == torch.bool


def test_T06_through_mt_losses(J):
    """Real path: B's mt_losses (teacher_targets on the weak view, then mix_by_box) -> aux tensors of sample 0."""
    T6 = J['T6']
    teacher, student = LogitsIdentity(), LogitsIdentity()
    bu = unlabeled_example_batch(J)
    bl = labeled_example_batch(J)
    _, _, aux = mt_losses(student, teacher, bl, bu, make_rule('fixed', 0.95, None), 0.95, False, torch.device('cpu'))
    assert aux['y_hat'][0].tolist() == T6['mix_y']
    assert (aux['conf'][0] - torch.tensor(T6['mix_k'])).abs().max().item() < TOL
    assert aux['pad'][0].int().tolist() == T6['U1_pad']
    assert aux['meta']['mix_src'] == [1, 0]
    # m_host is mixed with the same box
    assert torch.equal(aux['m'][0], (aux['conf'][0] >= 0.95).float())
