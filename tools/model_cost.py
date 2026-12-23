"""[new code] Model cost of any registered architecture / checkpoint, measured the same way as in TRIAL (spec 6).

    python tools/model_cost.py --arch deeplabv3plus_r101 [--ckpt run/final.pth] [--sizes 512,1024]
                               [--device cuda|cpu] [--nclass 8] [--out model_cost.json]
Parameters (total / trainable), GMACs with fvcore (null + reason when fvcore is missing), FPS fp16 batch 1 and peak
inference VRAM (GPU only). The checkpoint is optional: cost does not depend on the weights.
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from mt_oem.cost.model_cost import measure  # noqa: E402
from mt_oem.models import ARCHS, build_model  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--arch', default='deeplabv3plus_r101', choices=sorted(ARCHS))
    p.add_argument('--ckpt', default='')
    p.add_argument('--nclass', type=int, default=8)
    p.add_argument('--sizes', default='512,1024')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--out', default='model_cost.json')
    a = p.parse_args()
    device = torch.device(a.device)
    model = build_model(a.arch, nclass=a.nclass)
    if a.ckpt:
        sd = torch.load(a.ckpt, map_location='cpu', weights_only=False)
        if isinstance(sd, dict) and 'student' in sd:
            sd = sd['student']
        model.load_state_dict(sd)
    model.to(device).eval()
    cost = measure(model, device, sizes=tuple(int(s) for s in a.sizes.split(',')), arch=a.arch)
    cost['ckpt'] = a.ckpt or None
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(cost, f, indent=2)
    print(json.dumps({k: cost[k] for k in ('arch', 'params_total', 'params_trainable')}, indent=1))
    for s in cost['gmacs']:
        print('size %s: GMACs %s | FPS %s' % (s, cost['gmacs'][s].get('gmacs'), cost['fps'][s].get('fps')))
    print('-> %s' % a.out)


if __name__ == '__main__':
    main()
