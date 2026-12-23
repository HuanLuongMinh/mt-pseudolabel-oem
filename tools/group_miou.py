"""[new code] Regroup per-image results into mIoU per group (no GPU). The mIoU of a group sums the per-image
intersections/unions of its images (same rule as eval_log.csv), so `--by seen` reproduces miou_*_seen/unseen.

    python tools/group_miou.py --npz <run>/per_image/eval_it020000.npz --run_dir <run> --by labeled_bins
    python tools/group_miou.py --npz ... --run_dir <run> --by seen
    python tools/group_miou.py --npz ... --run_dir <run> --by city
    python tools/group_miou.py --npz ... --by custom --groups my_groups.json    # {"<file name or city>": "<group>"}

--by labeled_bins: city groups by the number of LABELED tiles the city has in this split, bins from --bins
  (default "0,2,5" -> 0 | 1-2 | 3-5 | >=6 labeled tiles).
Model: --key cm_S (student, default) | cm_T (teacher) | cm (tools/eval_offline.py output).
Writes <npz>_by_<by>.json next to the npz (or --out).
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from mt_oem.data.cities import city_of  # noqa: E402
from mt_oem.engine.metrics import iou_per_class, miou  # noqa: E402


def bin_label(n, edges):
    lo = 0
    for e in edges:
        if n <= e:
            return '%d' % e if lo == e else '%d-%d' % (lo, e)
        lo = e + 1
    return '>=%d' % lo


def assign(names, by, cities=None, edges=(0, 2, 5), custom=None):
    out = {}
    for n in names:
        c = city_of(n)
        if by == 'seen':
            out[n] = 'seen' if c in set(cities['seen']) else 'unseen'
        elif by == 'city':
            out[n] = c
        elif by == 'labeled_bins':
            nl = cities['table'].get(c, {}).get('labeled', 0)
            out[n] = 'labeled ' + bin_label(nl, edges)
        elif by == 'custom':
            g = custom.get(n, custom.get(c))
            if g is None:
                raise KeyError('no group for %s (city %s) in the custom file' % (n, c))
            out[n] = g
        else:
            raise ValueError(by)
    return out


def group_table(names, cm, groups):
    res = {}
    for g in sorted(set(groups.values()), key=str):
        idx = [k for k, n in enumerate(names) if groups[n] == g]
        tot = cm[idx].sum(0)
        res[g] = {'n_images': len(idx), 'miou': miou(tot),
                  'iou': [None if np.isnan(v) else 100.0 * v for v in iou_per_class(tot)]}
    res['all'] = {'n_images': len(names), 'miou': miou(cm.sum(0)),
                  'iou': [None if np.isnan(v) else 100.0 * v for v in iou_per_class(cm.sum(0))]}
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--npz', required=True)
    p.add_argument('--run_dir', default='')
    p.add_argument('--cities_json', default='')
    p.add_argument('--by', default='labeled_bins', choices=['labeled_bins', 'seen', 'city', 'custom'])
    p.add_argument('--bins', default='0,2,5')
    p.add_argument('--groups', default='')
    p.add_argument('--key', default='')
    p.add_argument('--out', default='')
    a = p.parse_args()
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except (AttributeError, ValueError):
        pass
    z = np.load(a.npz)
    key = a.key or ('cm_S' if 'cm_S' in z.files else 'cm')
    names, cm = [str(n) for n in z['names']], z[key]
    cities = None
    if a.by in ('seen', 'labeled_bins'):
        cj = a.cities_json
        if not cj and a.run_dir:
            cj = json.load(open(os.path.join(a.run_dir, 'config.json'), encoding='utf-8'))['cities_json']
            if not os.path.exists(cj):           # run dir copied elsewhere: use the copy inside it
                cj = os.path.join(a.run_dir, os.path.basename(cj))
        cities = json.load(open(cj, encoding='utf-8'))
    custom = json.load(open(a.groups, encoding='utf-8')) if a.by == 'custom' else None
    groups = assign(names, a.by, cities, tuple(int(x) for x in a.bins.split(',')), custom)
    res = group_table(names, cm, groups)
    print('%-22s %8s %8s' % ('group (%s, %s)' % (a.by, key), 'images', 'mIoU'))
    for g, r in res.items():
        flag = '   (< 10 images: unreliable)' if r['n_images'] < 10 and g != 'all' else ''
        print('%-22s %8d %8.2f%s' % (g, r['n_images'], r['miou'], flag))
    out = a.out or os.path.splitext(a.npz)[0] + '_by_%s_%s.json' % (a.by, key)
    with open(out, 'w', encoding='utf-8') as f:
        json.dump({'npz': a.npz, 'by': a.by, 'bins': a.bins, 'key': key, 'groups_of_images': groups,
                   'result': res}, f, indent=2)
    print('-> %s' % out)


if __name__ == '__main__':
    main()
