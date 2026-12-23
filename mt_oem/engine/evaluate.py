"""[new code] Validation of student AND teacher in one pass over the val set (spec 5).

- mode 'original': one forward on the whole image (AMP); 'sliding_window': windows of `window` px, stride 2/3,
  softmax averaged over the overlaps (used after a CUDA OOM; the caller switches modes).
- confusion matrices: all val, seen cities, unseen cities -> mIoU / IoU per class for S and T.
- teacher 4-zone fractions on valid val pixels (kappa_T vs tau, y_hat_T vs GT): confident-right, confident-wrong,
  unconfident-right, unconfident-wrong (diagnosis of problems 1 and 2; val GT only).
- student predicted-class distribution (collapse check, spec 9).
- full arrays of the fixed visualisation images (vis_ids) for the panels.
"""
import math

import numpy as np
import torch

from mt_oem.data.cities import city_of
from mt_oem.engine.metrics import confusion, iou_per_class, miou

MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])


@torch.no_grad()
def predict_prob(model, img, mode, nclass, window=512, amp=True):
    """img (1,3,H,W) on device -> softmax (1,C,H,W) float32."""
    dev = img.device.type
    if mode == 'original':
        with torch.autocast(device_type=dev, enabled=amp):
            out = model(img)
        return out.float().softmax(dim=1)
    if mode != 'sliding_window':
        raise ValueError('eval mode %r' % mode)
    _, _, H, W = img.shape
    stride = max(1, int(window * 2 / 3))
    prob = torch.zeros(1, nclass, H, W, device=img.device)
    count = torch.zeros(1, 1, H, W, device=img.device)
    ys = list(range(0, max(H - window, 0) + 1, stride))
    xs = list(range(0, max(W - window, 0) + 1, stride))
    if ys[-1] + window < H:
        ys.append(H - window)
    if xs[-1] + window < W:
        xs.append(W - window)
    for y in ys:
        for x in xs:
            y0, x0 = max(y, 0), max(x, 0)
            patch = img[:, :, y0:y0 + window, x0:x0 + window]
            with torch.autocast(device_type=dev, enabled=amp):
                out = model(patch)
            prob[:, :, y0:y0 + patch.shape[2], x0:x0 + patch.shape[3]] += out.float().softmax(dim=1)
            count[:, :, y0:y0 + patch.shape[2], x0:x0 + patch.shape[3]] += 1
    return prob / count.clamp(min=1)


def denormalize(img):
    x = img[0].float().cpu().numpy().transpose(1, 2, 0) * STD + MEAN
    return np.clip(x * 255.0 + 0.5, 0, 255).astype(np.uint8)


def per_image_miou(pred, gt, nclass):
    return miou(confusion(pred, gt, nclass))


@torch.no_grad()
def evaluate(student, teacher, loader, nclass, device, tau, mode='original', window=512, amp=True,
             seen_cities=(), vis_ids=()):
    student.eval()
    teacher.eval()
    seen_cities, vis_ids = set(seen_cities), set(vis_ids)
    cm = {(m, g): np.zeros((nclass, nclass), np.int64) for m in ('S', 'T') for g in ('all', 'seen', 'unseen')}
    zones = np.zeros(4, np.float64)          # conf-right, conf-wrong, unconf-right, unconf-wrong (teacher)
    pred_hist = np.zeros(nclass, np.float64)
    n_img = {'all': 0, 'seen': 0, 'unseen': 0}
    vis = []
    per_image = {'names': [], 'cm_S': [], 'cm_T': [], 'zones_T': []}   # for any later grouping, no GPU needed
    for batch in loader:
        img = batch['img'].to(device, non_blocking=True)
        gt = batch['mask'].to(device, non_blocking=True)
        name = batch['id'][0]
        group = 'seen' if city_of(name) in seen_cities else 'unseen'
        ps = predict_prob(student, img, mode, nclass, window, amp)
        pt = predict_prob(teacher, img, mode, nclass, window, amp)
        pred_s = ps.argmax(dim=1)
        conf_t, pred_t = pt.max(dim=1)
        per_image['names'].append(name)
        for key, pred in (('S', pred_s), ('T', pred_t)):
            c = confusion(pred, gt, nclass)
            cm[(key, 'all')] += c
            cm[(key, group)] += c
            per_image['cm_' + key].append(c)
        n_img['all'] += 1
        n_img[group] += 1
        valid = gt != 255
        right = (pred_t == gt) & valid
        conf = conf_t >= tau
        z = [float((conf & right).sum()), float((conf & ~right & valid).sum()),
             float((~conf & right).sum()), float((~conf & ~right & valid).sum())]
        zones += z
        per_image['zones_T'].append(z)
        pred_hist += torch.bincount(pred_s[valid], minlength=nclass)[:nclass].double().cpu().numpy()
        if name in vis_ids:
            g = gt[0].cpu().numpy()
            s, t = pred_s[0].cpu().numpy(), pred_t[0].cpu().numpy()
            vis.append({'name': name, 'city': city_of(name), 'group': group, 'image': denormalize(img),
                        'gt': g.astype(np.uint8), 'pred_s': s.astype(np.uint8), 'pred_t': t.astype(np.uint8),
                        'conf_t': conf_t[0].float().cpu().numpy(),
                        'miou_s': per_image_miou(s, g, nclass), 'miou_t': per_image_miou(t, g, nclass)})
    res = {'mode': mode, 'n_images': n_img, 'tau': tau}
    for key in ('S', 'T'):
        for g in ('all', 'seen', 'unseen'):
            c = cm[(key, g)]
            res['miou_%s_%s' % (key, g)] = miou(c) if c.sum() > 0 else float('nan')
        res['iou_%s' % key] = (100.0 * iou_per_class(cm[(key, 'all')])).tolist()
    tot = max(zones.sum(), 1.0)
    res['zones'] = {'conf_right': zones[0] / tot, 'conf_wrong': zones[1] / tot, 'unconf_right': zones[2] / tot,
                    'unconf_wrong': zones[3] / tot, 'n_valid': float(zones.sum())}
    res['pred_dist_student'] = (pred_hist / max(pred_hist.sum(), 1.0)).tolist()
    res['vis'] = sorted(vis, key=lambda v: (v['group'] != 'seen', v['name']))
    res['confusion_S'] = cm[('S', 'all')].tolist()
    res['confusion_T'] = cm[('T', 'all')].tolist()
    res['per_image'] = per_image
    return res


def save_per_image(path, per_image, **meta):
    """per-image confusion matrices (student, teacher) + teacher 4-zone pixel counts -> compressed npz."""
    np.savez_compressed(path, names=np.array(per_image['names']),
                        cm_S=np.stack(per_image['cm_S']).astype(np.int64),
                        cm_T=np.stack(per_image['cm_T']).astype(np.int64),
                        zones_T=np.array(per_image['zones_T'], dtype=np.float64),
                        zone_order=np.array(['conf_right', 'conf_wrong', 'unconf_right', 'unconf_wrong']),
                        **{k: np.array(v) for k, v in meta.items()})


def is_nan(x):
    return isinstance(x, float) and math.isnan(x)
