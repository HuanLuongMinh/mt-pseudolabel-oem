"""T1 - split labeled pixels by GT (right / wrong), GT 255 dropped. Answers: JSON block of the example (T1_T2)."""
import torch

from _dawf_helpers import LogitsIdentity, labeled_gpu_batch
from mt_dawf.labeled_stats import labeled_teacher_moments
from mt_dawf.threshold import group_moments

TOL = 1e-6


def _expected(J, g):
    kp, kn = J['T1_T2']['kpos'][g], J['T1_T2']['kneg'][g]
    return [len(kp), sum(kp), sum(k * k for k in kp), len(kn), sum(kn), sum(k * k for k in kn)]


def test_T01_group_moments_per_gpu_drops_255(J):
    for g in (0, 1):
        kp, kn = J['T1_T2']['kpos'][g], J['T1_T2']['kneg'][g]
        ign = J['T1_T2']['ignored_255'] if g == 0 else []
        conf = torch.tensor(kp + kn + ign, dtype=torch.float32)
        y_hat = torch.tensor([1] * len(kp) + [0] * len(kn) + [1] * len(ign))
        y = torch.tensor([1] * (len(kp) + len(kn)) + [255] * len(ign))
        mom = group_moments(conf, y_hat, y)
        assert mom.dtype == torch.float64 and tuple(mom.shape) == (6,)
        exp = _expected(J, g)
        for a, b in zip(mom.tolist(), exp):
            assert abs(a - b) < TOL, (g, mom.tolist(), exp)


def test_T01_ignored_pixel_never_counted_even_if_yhat_equals_nothing(J):
    # a pixel with GT 255 is neither right nor wrong, whatever y_hat is
    conf = torch.tensor([0.99, 0.99, 0.99])
    y = torch.tensor([255, 255, 255])
    y_hat = torch.tensor([0, 1, 2])
    assert group_moments(conf, y_hat, y).abs().sum().item() == 0.0


def test_T01_through_teacher_targets_of_B(J):
    """Real path: labeled_teacher_moments -> B's teacher_targets (eval, no_grad, fp32 softmax) -> group_moments."""
    teacher = LogitsIdentity()
    for g in (0, 1):
        b = labeled_gpu_batch(J, g)
        mom, y_hat, conf = labeled_teacher_moments(teacher, b['img'], b['mask'], amp=False)
        exp = _expected(J, g)
        assert mom[0].item() == exp[0] and mom[3].item() == exp[3]
        for a, e in zip(mom.tolist(), exp):
            assert abs(a - e) < TOL, (g, mom.tolist(), exp)
        if g == 0:   # the 0.99 pixel exists in the teacher output but is not in any group
            assert (conf - 0.99).abs().min().item() < 1e-6
