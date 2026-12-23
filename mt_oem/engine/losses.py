"""[new code] One mean-teacher step (spec 2.2) without the optimizer: targets, CutMix, weights, losses, statistics.

    1. labeled weak view -> student -> L_sup = CE(p_l, y_l), ignore 255
    2. unlabeled weak view -> teacher (no_grad) -> y_hat = argmax p_t, kappa = max p_t, m = 1[kappa >= tau]
    3. strong view of the same crop, CutMix inside the batch: sample i takes the box region from sample flip(i)
    4. the SAME box mixes y_hat, kappa, m, padding and (oracle only) the hidden GT
    5. w = weight_fn(y_hat, kappa, m, meta[, gt]); w = 0 on padding
    6. L_u = (1/|Omega|) sum_{i in Omega} w_i CE(p_s_i, y_hat_i), Omega = non-padding pixels of the mixed crop
The teacher never sees the strong view; the student never sees the weak unlabeled view.
"""
import torch
import torch.nn.functional as F

from mt_oem.weighting.base import apply_weight_fn

IGNORE = 255


def mix_by_box(x, box):
    """x: (B, ...) with spatial dims last two; box: (B, H, W) {0,1}. Inside the box take the partner flip(0)."""
    b = box.bool()
    while b.dim() < x.dim():
        b = b.unsqueeze(1)
    return torch.where(b, x.flip(0), x)


def partner_index(n):
    return list(range(n))[::-1]


@torch.no_grad()
def teacher_targets(teacher, img_w, tau, amp):
    teacher.eval()
    with torch.autocast(device_type=img_w.device.type, enabled=amp):
        logits = teacher(img_w)
    prob = logits.float().softmax(dim=1)
    conf, y_hat = prob.max(dim=1)
    return y_hat, conf, (conf >= tau).float()


def mt_losses(student, teacher, batch_l, batch_u, weight_fn, tau, amp, device):
    """Returns (loss_sup, loss_u, aux). aux holds the mixed tensors and sums for the logs."""
    x_l = batch_l['img'].to(device, non_blocking=True)
    y_l = batch_l['mask'].to(device, non_blocking=True)
    u_w = batch_u['img_w'].to(device, non_blocking=True)
    u_s = batch_u['img_s'].to(device, non_blocking=True)
    pad = batch_u['pad'].to(device, non_blocking=True).bool()
    box = batch_u['cutmix'].to(device, non_blocking=True)
    gt = batch_u.get('gt')
    if weight_fn.needs_gt:
        assert gt is not None, 'oracle %r needs the hidden GT from the loader' % weight_fn.weight_name
        gt = gt.to(device, non_blocking=True)
    else:
        assert gt is None, 'ORACLE=none: the loader must not create a hidden-GT tensor'

    # 2. teacher on the weak view only
    y_hat, conf, m = teacher_targets(teacher, u_w, tau, amp)

    # 3-4. CutMix with one box per sample, applied identically to the image and every target
    u_s_mix = mix_by_box(u_s, box)
    y_hat_m, conf_m, m_m, pad_m = (mix_by_box(t, box) for t in (y_hat, conf, m, pad))
    gt_m = mix_by_box(gt, box) if gt is not None else None
    meta = dict(batch_u['meta'])
    src = partner_index(u_w.shape[0])
    meta['mix_src'] = src
    meta['mix_src_id'] = [meta['id'][j] for j in src] if 'id' in meta else None

    # 5. weights (padding forced to 0 inside apply_weight_fn)
    w = apply_weight_fn(weight_fn, y_hat_m, conf_m, m_m, meta, pad_m, gt=gt_m)

    # student: labeled weak + unlabeled strong in one forward (BatchNorm sees both)
    n_l = x_l.shape[0]
    with torch.autocast(device_type=device.type, enabled=amp):
        logits = student(torch.cat([x_l, u_s_mix], dim=0))
    logits_l, logits_u = logits[:n_l].float(), logits[n_l:].float()

    # 1. supervised
    if bool((y_l != IGNORE).any()):
        loss_sup = F.cross_entropy(logits_l, y_l, ignore_index=IGNORE)
    else:
        loss_sup = logits_l.sum() * 0.0
    # 6. unsupervised, divided by |Omega|
    omega = ~pad_m
    n_omega = omega.sum()
    ce_u = F.cross_entropy(logits_u, y_hat_m, reduction='none')
    loss_u = (w * ce_u * omega.float()).sum() / n_omega.clamp(min=1).float()

    with torch.no_grad():
        om = omega.float()
        sums = {'n_omega': float(n_omega), 'sum_m': float((m_m * om).sum()), 'sum_w': float((w * om).sum()),
                'sum_w2': float((w * w * om).sum())}
        if gt_m is not None:
            known = (gt_m != IGNORE) & omega
            right = (y_hat_m == gt_m) & known
            wrong = (y_hat_m != gt_m) & known
            sums['conf_wrong'] = float(((m_m > 0) & wrong).sum())
            sums['unconf_right'] = float(((m_m == 0) & right).sum())
    aux = {'y_hat': y_hat_m, 'conf': conf_m, 'm': m_m, 'pad': pad_m, 'gt': gt_m, 'w': w, 'ce_u': ce_u,
           'u_s_mix': u_s_mix, 'meta': meta, 'sums': sums}
    return loss_sup, loss_u, aux


def legacy_unsup_loss(ce_u, m, pad):
    """Reference implementation without the socket ('nhân thẳng m'), for the spec 4.3 / 8.3 check."""
    omega = (~pad).float()
    return (ce_u * m * omega).sum() / omega.sum().clamp(min=1)
