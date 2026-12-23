"""[new code] Evaluate ONE checkpoint offline on the val set -> per-image confusion matrices (npz).

    python tools/eval_offline.py --run_dir <run> --ckpt <run>/final.pth [--out final_per_image.npz]
    python tools/eval_offline.py --run_dir <run> --ckpt <run>/teacher_10000.pth
    python tools/eval_offline.py --run_dir <run> --ckpt <run>/last.pth --which teacher

Data, val list, tau and architecture come from <run>/config.json (same inference as during training: whole image,
AMP on GPU; --mode sliding_window if needed). The npz holds names, cm (n, C, C), zones (n, 4) of THIS model's
kappa vs tau; regroup it with tools/group_miou.py (no GPU).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from mt_oem.data.oem_dataset import OEMDataset  # noqa: E402
from mt_oem.engine.evaluate import predict_prob  # noqa: E402
from mt_oem.engine.metrics import confusion, iou_per_class, miou  # noqa: E402
from mt_oem.models import build_model  # noqa: E402


def load_state(path, which):
    sd = torch.load(path, map_location='cpu', weights_only=False)
    if isinstance(sd, dict) and which in sd and isinstance(sd[which], dict):     # last.pth
        sd = sd[which]
    return sd


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run_dir', required=True)
    p.add_argument('--ckpt', required=True)
    p.add_argument('--which', default='student', choices=['student', 'teacher'], help='only for last.pth')
    p.add_argument('--mode', default='original', choices=['original', 'sliding_window'])
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--config', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'configs',
                                                    'oem.yaml'))
    p.add_argument('--out', default='')
    a = p.parse_args()
    c = json.load(open(os.path.join(a.run_dir, 'config.json'), encoding='utf-8'))
    cfg = yaml.safe_load(open(a.config, encoding='utf-8'))
    dev = torch.device(a.device)
    amp = dev.type == 'cuda' and bool(c.get('amp', True))
    model = build_model(c.get('arch', 'deeplabv3plus_r101'), nclass=cfg['nclass'],
                        replace_stride_with_dilation=cfg['replace_stride_with_dilation'], dilations=cfg['dilations'])
    model.load_state_dict(load_state(a.ckpt, a.which))
    model.to(dev).eval()
    ds = OEMDataset(c['data_root'], 'val', c['val_list'])
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=2 if dev.type == 'cuda' else 0)
    tau = float(c['tau'])
    names, cms, zones = [], [], []
    t0 = time.time()
    with torch.no_grad():
        for b in loader:
            img, gt = b['img'].to(dev), b['mask'].to(dev)
            prob = predict_prob(model, img, a.mode, cfg['nclass'], window=int(c.get('crop_size', 512)), amp=amp)
            conf, pred = prob.max(dim=1)
            names.append(b['id'][0])
            cms.append(confusion(pred, gt, cfg['nclass']))
            valid = gt != 255
            right = (pred == gt) & valid
            hi = conf >= tau
            zones.append([float((hi & right).sum()), float((hi & ~right & valid).sum()), float((~hi & right).sum()),
                          float((~hi & ~right & valid).sum())])
    cm = np.stack(cms)
    out = a.out or os.path.splitext(a.ckpt)[0] + ('_%s' % a.which if a.ckpt.endswith('last.pth') else '') + \
        '_per_image.npz'
    np.savez_compressed(out, names=np.array(names), cm=cm, zones=np.array(zones),
                        zone_order=np.array(['conf_right', 'conf_wrong', 'unconf_right', 'unconf_wrong']),
                        ckpt=np.array(os.path.abspath(a.ckpt)), mode=np.array(a.mode), tau=np.array(tau),
                        class_names=np.array(cfg['class_names']))
    tot = cm.sum(0)
    print('[eval_offline] %s: %d images, %s mode, %.0f s | mIoU %.2f | IoU %s' % (
        a.ckpt, len(names), a.mode, time.time() - t0, miou(tot),
        ' '.join('%.1f' % (100 * v) for v in iou_per_class(tot))))
    print('[eval_offline] -> %s   (regroup: python tools/group_miou.py --npz %s --run_dir %s --by labeled_bins)'
          % (out, out, a.run_dir))


if __name__ == '__main__':
    main()
