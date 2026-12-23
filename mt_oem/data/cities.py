"""[new code] City of an OEM tile and the seen / unseen split of the val cities (spec 1.2).

City = file name without extension, minus the trailing `_<number>` (e.g. buenos_aires_54.tif -> buenos_aires).
A city is SEEN when at least one of its tiles is in the labeled list of the split, UNSEEN otherwise.
A name that does not match `<city>_<number>.<ext>` is an error (never guessed).

    python -m mt_oem.data.cities --part_dir <dir with labeled.txt, unlabeled.txt> --val_list val.txt --out cities_1_8.json
"""
import argparse
import json
import os
import re
import sys
from collections import OrderedDict

_RX = re.compile(r'^(?P<city>.+?)_(?P<num>\d+)\.(tif|tiff|png)$', re.IGNORECASE)
MIN_VAL_PER_GROUP = 10


class CityParseError(ValueError):
    pass


def city_of(name):
    m = _RX.match(os.path.basename(name))
    if not m:
        raise CityParseError('cannot extract the city from file name %r (expected <city>_<number>.tif)' % name)
    return m.group('city')


def _names(list_path):
    with open(list_path, encoding='utf-8') as f:
        return [os.path.basename(l.split()[0]) for l in f if l.strip()]


def build_city_table(labeled, unlabeled, val):
    """labeled / unlabeled / val: lists of file names. Returns the cities dict written to cities_<split>.json."""
    bad = []
    for n in labeled + unlabeled + val:
        try:
            city_of(n)
        except CityParseError:
            bad.append(n)
    if bad:
        raise CityParseError('%d file names without a city: %s' % (len(bad), bad[:20]))
    table = {}
    for key, names in (('labeled', labeled), ('unlabeled', unlabeled), ('val', val)):
        for n in names:
            table.setdefault(city_of(n), {'labeled': 0, 'unlabeled': 0, 'val': 0})[key] += 1
    seen = sorted(c for c, v in table.items() if v['labeled'] > 0)
    unseen = sorted(c for c, v in table.items() if v['labeled'] == 0)
    val_seen = [n for n in val if city_of(n) in set(seen)]
    val_unseen = [n for n in val if city_of(n) in set(unseen)]
    warnings = []
    for g, lst in (('seen', val_seen), ('unseen', val_unseen)):
        if len(lst) < MIN_VAL_PER_GROUP:
            warnings.append('val group %s has only %d images (< %d): its mIoU is unreliable'
                            % (g, len(lst), MIN_VAL_PER_GROUP))
    return OrderedDict([
        ('rule', 'seen = city with >= 1 labeled tile in this split; unseen = no labeled tile'),
        ('n_cities', len(table)), ('seen', seen), ('unseen', unseen),
        ('n_val_seen', len(val_seen)), ('n_val_unseen', len(val_unseen)),
        ('val_seen', sorted(val_seen)), ('val_unseen', sorted(val_unseen)),
        ('warnings', warnings),
        ('table', OrderedDict(sorted(table.items()))),
    ])


def format_table(info):
    lines = ['%-28s %8s %10s %6s  %s' % ('city', 'labeled', 'unlabeled', 'val', 'group')]
    for c, v in info['table'].items():
        lines.append('%-28s %8d %10d %6d  %s' % (c, v['labeled'], v['unlabeled'], v['val'],
                                                 'seen' if c in info['seen'] else 'UNSEEN'))
    lines.append('cities %d: seen %d, unseen %d | val images: seen %d, unseen %d' % (
        info['n_cities'], len(info['seen']), len(info['unseen']), info['n_val_seen'], info['n_val_unseen']))
    for w in info['warnings']:
        lines.append('WARNING: ' + w)
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--part_dir', required=True)
    p.add_argument('--val_list', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    try:
        info = build_city_table(_names(os.path.join(a.part_dir, 'labeled.txt')),
                                _names(os.path.join(a.part_dir, 'unlabeled.txt')), _names(a.val_list))
    except CityParseError as e:
        print('[cities] ERROR: %s' % e, flush=True)
        sys.exit(2)
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(info, f, indent=2)
    print(format_table(info))
    print('[cities] written %s' % a.out)


if __name__ == '__main__':
    main()
