"""[new code] Check that a checkpoint fits the deep-stem ResNet of mt_oem (>= 95% of the keys, spec 1 / 9).

    python tools/check_pretrained.py --path pretrained/resnet101.pth [--arch resnet101] [--report out.json]
Exit code 0 accepted, 2 rejected.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from mt_oem.models import resnet  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--path', required=True)
    p.add_argument('--arch', default='resnet101')
    p.add_argument('--min_match', type=float, default=0.95)
    p.add_argument('--report', default='')
    a = p.parse_args()
    model = resnet.__dict__[a.arch](pretrained=None, replace_stride_with_dilation=[False, False, True])
    try:
        rep = resnet.load_pretrained_backbone(model, a.path, a.min_match)
        ok = True
    except resnet.PretrainedMismatch as e:
        print('[pretrained] REJECTED: %s' % e)
        sys.exit(2)
    print('[pretrained] %s: %d/%d model keys matched (%.1f%%) | missing %d | unexpected %d (fc.* ignored) | '
          'wrong shape %d -> %s' % (a.path, rep['n_matched'], rep['n_model_keys'], 100 * rep['match_ratio'],
                                     len(rep['missing']), len(rep['unexpected']), len(rep['wrong_shape']),
                                     'accepted' if ok else 'rejected'))
    if a.report:
        with open(a.report, 'w', encoding='utf-8') as f:
            json.dump(rep, f, indent=2)


if __name__ == '__main__':
    main()
