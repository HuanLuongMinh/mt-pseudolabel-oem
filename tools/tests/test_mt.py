"""Spec 8 items 3 (L_u socket = legacy), 4 (CutMix), 6 (oracle weights), 7 (EMA teacher) + socket checks."""
import pytest
import torch
import torch.nn as nn

from mt_oem.engine.ema import ema_coeff, ema_update, make_teacher
from mt_oem.engine.losses import legacy_unsup_loss, mix_by_box, mt_losses
from mt_oem.weighting import apply_weight_fn, available, get_weight_fn


class TinySeg(nn.Module):
    """Small stand-in segmentation net (CPU speed); the step logic does not depend on the architecture."""

    def __init__(self, nclass=8):
        super().__init__()
        self.backbone = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU())
        self.head = nn.Conv2d(8, nclass, 1)

    def forward(self, x):
        return self.head(self.backbone(x))


def _batch(n=2, h=32, w=32, need_gt=False, seed=0):
    g = torch.Generator().manual_seed(seed)
    pad = torch.zeros(n, h, w, dtype=torch.bool)
    pad[0, :, -5:] = True                                     # sample 0 padded on the right
    box = torch.zeros(n, h, w)
    box[0, 4:12, 6:20] = 1
    box[1, 20:30, 2:9] = 1
    bu = {'img_w': torch.randn(n, 3, h, w, generator=g), 'img_s': torch.randn(n, 3, h, w, generator=g),
          'pad': pad, 'cutmix': box, 'meta': {'id': ['a_%d.tif' % k for k in range(n)], 'index': torch.arange(n)}}
    if need_gt:
        gt = torch.randint(0, 8, (n, h, w), generator=g)
        gt[:, :3, :] = 255
        bu['gt'] = gt
    bl = {'img': torch.randn(n, 3, h, w, generator=g), 'mask': torch.randint(0, 8, (n, h, w), generator=g)}
    return bl, bu


def test_registry_has_b_and_oracles():
    assert {'none', 'o1', 'o2', 'o3'} <= set(available())
    assert not get_weight_fn('none').needs_gt
    assert all(get_weight_fn(o).needs_gt for o in ('o1', 'o2', 'o3'))


# ---- 8.3 L_u via the socket == legacy "multiply by m" ---------------------------------------
def test_lu_socket_equals_legacy():
    torch.manual_seed(0)
    student, teacher = TinySeg(), make_teacher(TinySeg())
    bl, bu = _batch()
    _, loss_u, aux = mt_losses(student, teacher, bl, bu, get_weight_fn('none'), tau=0.2, amp=False,
                               device=torch.device('cpu'))
    legacy = legacy_unsup_loss(aux['ce_u'], aux['m'], aux['pad'])
    assert abs(loss_u.item() - legacy.item()) <= 1e-6
    assert 0 < aux['sums']['sum_m'] < aux['sums']['n_omega']    # the threshold really selects pixels


def test_oracle_none_rejects_gt_and_oracles_need_it():
    student, teacher = TinySeg(), make_teacher(TinySeg())
    bl, bu = _batch(need_gt=True)
    with pytest.raises(AssertionError):
        mt_losses(student, teacher, bl, bu, get_weight_fn('none'), 0.5, False, torch.device('cpu'))
    bl, bu = _batch(need_gt=False)
    with pytest.raises(AssertionError):
        mt_losses(student, teacher, bl, bu, get_weight_fn('o3'), 0.5, False, torch.device('cpu'))


def test_lu_divided_by_omega_not_sum_w():
    student, teacher = TinySeg(), make_teacher(TinySeg())
    bl, bu = _batch(need_gt=True)
    _, loss_u, aux = mt_losses(student, teacher, bl, bu, get_weight_fn('o3'), 0.5, False, torch.device('cpu'))
    omega = ~aux['pad']
    expect = (aux['w'] * aux['ce_u'] * omega.float()).sum() / omega.sum()
    assert torch.allclose(loss_u, expect, atol=1e-7)
    assert float(aux['w'][aux['pad']].abs().sum()) == 0.0       # padding -> w = 0


# ---- 8.4 CutMix: same box on image, y_hat, kappa, padding, gt -------------------------------
def test_cutmix_same_box_on_every_tensor():
    n, h, w = 2, 16, 16
    box = torch.zeros(n, h, w)
    box[0, 2:7, 3:11] = 1
    box[1, 9:15, 1:5] = 1
    # synthetic tensors with known per-sample constant values
    img = torch.stack([torch.full((3, h, w), 10.0), torch.full((3, h, w), 20.0)])
    y = torch.stack([torch.full((h, w), 1), torch.full((h, w), 2)])
    k = torch.stack([torch.full((h, w), 0.1), torch.full((h, w), 0.2)])
    pad = torch.stack([torch.zeros(h, w, dtype=torch.bool), torch.ones(h, w, dtype=torch.bool)])
    gt = torch.stack([torch.full((h, w), 5), torch.full((h, w), 6)])
    mi, my, mk, mp, mg = (mix_by_box(t, box) for t in (img, y, k, pad, gt))
    for i, j in ((0, 1), (1, 0)):
        b = box[i].bool()
        assert (mi[i][:, b] == img[j, 0, 0, 0]).all() and (mi[i][:, ~b] == img[i, 0, 0, 0]).all()
        for mixed, orig in ((my, y), (mk, k), (mp, pad), (mg, gt)):
            assert (mixed[i][b] == orig[j][b]).all() and (mixed[i][~b] == orig[i][~b]).all()
    # inside the training step: mixed y_hat / kappa / m / pad come from the same box as the strong image
    student, teacher = TinySeg(), make_teacher(TinySeg())
    bl, bu = _batch(need_gt=True)
    _, _, aux = mt_losses(student, teacher, bl, bu, get_weight_fn('o3'), 0.5, False, torch.device('cpu'))
    b = bu['cutmix'].bool()
    assert torch.equal(aux['u_s_mix'][0][:, b[0]], bu['img_s'][1][:, b[0]])
    assert torch.equal(aux['pad'][0][b[0]], bu['pad'][1][b[0]]) and torch.equal(aux['gt'][0][b[0]], bu['gt'][1][b[0]])
    assert aux['meta']['mix_src'] == [1, 0] and aux['meta']['mix_src_id'] == ['a_1.tif', 'a_0.tif']


# ---- 8.6 oracle weights ---------------------------------------------------------------------
def test_oracle_weight_table():
    #            conf-right  conf-wrong  unconf-right  unconf-wrong  conf-ignore  unconf-ignore
    y_hat = torch.tensor([[[1, 1, 2, 2, 3, 3]]])
    gt = torch.tensor([[[1, 0, 2, 0, 255, 255]]])
    m = torch.tensor([[[1., 1., 0., 0., 1., 0.]]])
    conf = torch.tensor([[[.99, .99, .5, .5, .99, .5]]])
    pad = torch.zeros_like(gt, dtype=torch.bool)
    expect = {'none': [1, 1, 0, 0, 1, 0],
              'o1': [1, 0, 0, 0, 1, 0],
              'o2': [1, 1, 1, 0, 1, 0],
              'o3': [1, 0, 1, 0, 1, 0]}
    for name, e in expect.items():
        fn = get_weight_fn(name)
        w = apply_weight_fn(fn, y_hat, conf, m, {}, pad, gt=gt if fn.needs_gt else None)
        assert w.flatten().tolist() == e, name
    w = apply_weight_fn(get_weight_fn('o3'), y_hat, conf, m, {}, torch.ones_like(pad), gt=gt)
    assert float(w.sum()) == 0.0                                  # padding always 0


def test_label_is_always_teacher_y_hat():
    """Oracles re-weight only: the CE target is y_hat even where gt differs."""
    student, teacher = TinySeg(), make_teacher(TinySeg())
    bl, bu = _batch(need_gt=True)
    _, _, aux = mt_losses(student, teacher, bl, bu, get_weight_fn('o2'), 0.5, False, torch.device('cpu'))
    with torch.no_grad():
        logits = student(torch.cat([bl['img'], aux['u_s_mix']]))[2:]
    ce_yhat = nn.functional.cross_entropy(logits, aux['y_hat'], reduction='none')
    assert torch.allclose(ce_yhat, aux['ce_u'], atol=1e-5)


# ---- 8.7 EMA teacher ------------------------------------------------------------------------
def test_ema_teacher():
    torch.manual_seed(0)
    student = TinySeg()
    teacher = make_teacher(student)
    assert not any(p.requires_grad for p in teacher.parameters()) and not teacher.training
    opt = torch.optim.SGD(student.parameters(), lr=0.5)
    bl, bu = _batch(need_gt=False)
    for t in range(3):
        old = [p.detach().clone() for p in teacher.parameters()]
        loss_sup, loss_u, _ = mt_losses(student, teacher, bl, bu, get_weight_fn('none'), 0.3, False,
                                        torch.device('cpu'))
        opt.zero_grad()
        (loss_sup + loss_u).backward()
        opt.step()
        a = ema_update(teacher, student, t, 0.99)
        assert a == ema_coeff(t, 0.99) == min(1 - 1 / (t + 1), 0.99)
        for po, pt, ps in zip(old, teacher.parameters(), student.parameters()):
            assert torch.allclose(pt, a * po + (1 - a) * ps.detach(), atol=1e-7)
        assert all(p.grad is None for p in teacher.parameters())
    assert ema_coeff(10 ** 6, 0.99) == 0.99
    assert ema_coeff(0, 0.99) == 0.0                              # first step: teacher = student
