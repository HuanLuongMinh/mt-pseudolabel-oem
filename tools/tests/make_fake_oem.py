"""Synthetic OpenEarthMap-like data + fake pretrained weights for the CPU tests (spec 8.1).

    python tools/tests/make_fake_oem.py --out <dir> [--n_train 32 --n_val 8 --size 1024]

<dir>/oem/images/{train,val}/<city>_<n>.tif  RGB uint8
<dir>/oem/label/{train,val}/<city>_<n>.tif   uint8 labels 0..8 (0 = unknown)
<dir>/model_lab/resnet101.pth                deep-stem ResNet-101 keys (+ fc.*) -> must load 100%
<dir>/bad_weights/*.pth                      torchvision / no deep stem -> must be rejected (< 95%)

Origin (PROVENANCE.md): Huan's own tools/tests/make_fake_oem.py in CCVC_Demo (commit b44dc57). Changed: file names
<city>_<n>.tif over 5 cities with uneven counts, default size 1024, weights built from mt_oem's ResNet.
"""
import argparse
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from mt_oem.models import resnet  # noqa: E402

CITIES = ['aachen', 'buenos_aires', 'dowa', 'lubuskie', 'melbourne']


def blob_label(rs, h, w):
    """Piecewise-constant label map with a few rectangles of classes 1..8 and some 0 (unknown)."""
    lab = np.full((h, w), rs.randint(1, 9), dtype=np.uint8)
    for _ in range(rs.randint(4, 10)):
        y, x = rs.randint(0, h), rs.randint(0, w)
        dy, dx = rs.randint(h // 10, h // 2), rs.randint(w // 10, w // 2)
        lab[y:y + dy, x:x + dx] = rs.randint(0, 9) if rs.rand() < 0.15 else rs.randint(1, 9)
    return lab


def image_from_label(rs, lab, colors):
    img = colors[lab].astype(np.float32) + rs.normal(0, 20, size=lab.shape + (3,))
    return np.clip(img, 0, 255).astype(np.uint8)


def fake_weights(out):
    model = resnet.ResNet(resnet.Bottleneck, [3, 4, 23, 3], replace_stride_with_dilation=[False, False, True])
    good = dict(model.state_dict())
    good['fc.weight'] = torch.zeros(1000, 2048)
    good['fc.bias'] = torch.zeros(1000)
    os.makedirs(os.path.join(out, 'model_lab'), exist_ok=True)
    torch.save(good, os.path.join(out, 'model_lab', 'resnet101.pth'))
    # like the real UniMatch resnet101.pth: no BatchNorm num_batches_tracked buffers -> must be accepted (100%)
    old_style = {k: v for k, v in good.items() if not k.endswith('num_batches_tracked')}
    os.makedirs(os.path.join(out, 'model_lab_old_style'), exist_ok=True)
    torch.save(old_style, os.path.join(out, 'model_lab_old_style', 'resnet101.pth'))
    bad_dir = os.path.join(out, 'bad_weights')
    os.makedirs(bad_dir, exist_ok=True)
    import torchvision
    torch.save(torchvision.models.resnet101().state_dict(), os.path.join(bad_dir, 'torchvision.pth'))
    torch.save({k: v for k, v in good.items() if not k.startswith(('conv1', 'layer4'))},
               os.path.join(bad_dir, 'no_stem_no_layer4.pth'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    parser.add_argument('--n_train', type=int, default=32)
    parser.add_argument('--n_val', type=int, default=8)
    parser.add_argument('--size', type=int, default=1024, help='tile side; every 4th tile uses 3/4 of it')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--no_weights', action='store_true')
    args = parser.parse_args()
    rs = np.random.RandomState(args.seed)
    colors = rs.randint(0, 256, size=(9, 3))     # one colour per class: the task is learnable

    root = os.path.join(args.out, 'oem')
    for split, n in (('train', args.n_train), ('val', args.n_val)):
        os.makedirs(os.path.join(root, 'images', split), exist_ok=True)
        os.makedirs(os.path.join(root, 'label', split), exist_ok=True)
        for k in range(n):
            side = args.size if k % 4 else (args.size * 3) // 4
            lab = blob_label(rs, side, side)
            city = CITIES[(k * k + k // 3) % len(CITIES)] if split == 'train' else CITIES[k % len(CITIES)]
            name = '%s_%d.tif' % (city, k)
            Image.fromarray(image_from_label(rs, lab, colors), mode='RGB').save(
                os.path.join(root, 'images', split, name))
            Image.fromarray(lab, mode='L').save(os.path.join(root, 'label', split, name))
    if not args.no_weights:
        fake_weights(args.out)
    print('fake OEM: %d train / %d val tiles (%d px) in %s' % (args.n_train, args.n_val, args.size, root))


if __name__ == '__main__':
    main()
