"""Find and verify every Kaggle input of the DAWF / TAU080 runs (spec 2.4, 8, 10).

    eval "$(python dawf_tools/find_inputs.py [--search_root /kaggle/input] [--report F] [--design_out D] ...)"

stdout = only KEY=VALUE lines (shell-quoted) for `eval`:
  DATA_ROOT PRETRAINED B_RUN_DIR B_PART_DIR LABELED_LIST UNLABELED_LIST VAL_LIST SPLIT_INFO DESIGN_LIST DESIGN_SOURCE
  LABELED_MD5_OK UNLABELED_MD5_OK VAL_MD5_OK DESIGN_MD5_OK INPUTS_REPORT
stderr = human-readable log. Exit 2 (with a Vietnamese + English message) when an input is missing, ambiguous or an
md5 differs (spec 10: stop and ask Huan). --allow_md5_mismatch turns md5 problems into warnings (fake-data tests).

Search (os.walk under --search_root, depth <= 12, never descending into images/ label/ per_image/ dirs). Kaggle
mounts inputs as /kaggle/input/datasets/<owner>/<slug>/..., /kaggle/input/notebooks/<owner>/<slug>/... or the old
/kaggle/input/<slug>/...; the walk covers all three. Patterns:
- DATA_ROOT  : a dir holding images/{train,val} and label/{train,val}; preferred = data_root recorded by B in
               split_info.json when it still exists, else the unique hit (several hits -> the one holding the
               listed images; still several -> error).
- PRETRAINED : any resnet101.pth; a path containing model_lab / model-lab is preferred (tools/common.sh of B).
- B_RUN_DIR  : */exp/oem_mt/<split_tag>/mt_none/it20000/seed0 with train_log.csv and config.json.
- B_PART_DIR : <root of B_RUN_DIR>/partitions/oem/<split_tag>, else any */<split_tag>/ with labeled.txt,
               unlabeled.txt, split_info.json. VAL_LIST = <B_PART_DIR>/../val.txt.
- DESIGN_LIST: any design.txt (e.g. */offline_daw/splits/design.txt) with md5 313a5d98...; none -> rebuilt from
               unlabeled.txt into --design_out with dawf_tools/make_design.py (DESIGN_SOURCE=rebuilt).
md5: labeled 558e4e14..., unlabeled ccf98102... (Offline/daw_offline/splits.py); val = val_md5 recorded by B in
config.json and split_info.json (both must agree); the md5s B recorded for labeled/unlabeled must match too.
Paths given explicitly (--data_root, --pretrained, --b_run_dir, --b_part_dir, --design_list) skip the search.
"""
import argparse
import json
import os
import shlex
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from dawf_tools.make_design import make_design  # noqa: E402
from mt_dawf.leakcheck import DESIGN_MD5, LABELED_MD5, UNLABELED_MD5, md5_file  # noqa: E402

PRUNE = {'images', 'label', 'labels', 'per_image', 'panels', '.git', '__pycache__'}
MAX_DEPTH = 12


def log(msg):
    print('[find_inputs] ' + msg, file=sys.stderr, flush=True)


def norm(p):
    return p.replace(os.sep, '/') if p else p


def read_json(path):
    try:
        with open(path, encoding='utf-8') as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def is_data_root(d):
    return all(os.path.isdir(os.path.join(d, a, b)) for a in ('images', 'label') for b in ('train', 'val'))


def walk(search_root, split_tag, b_rel):
    """One pass over the input tree -> dict of candidate lists."""
    hits = {'data_root': [], 'pth': [], 'b_run': [], 'part': [], 'design': []}
    if not os.path.isdir(search_root):
        return hits
    tail = '/exp/oem_mt/%s/%s' % (split_tag, b_rel)
    base_depth = os.path.abspath(search_root).rstrip(os.sep).count(os.sep)
    for dirpath, dirnames, filenames in os.walk(search_root):
        depth = os.path.abspath(dirpath).count(os.sep) - base_depth
        if is_data_root(dirpath):
            hits['data_root'].append(dirpath)
            dirnames[:] = []
            continue
        files = set(filenames)
        np_ = norm(dirpath)
        if 'resnet101.pth' in files:
            hits['pth'].append(os.path.join(dirpath, 'resnet101.pth'))
        if np_.endswith(tail) and {'train_log.csv', 'config.json'} <= files:
            hits['b_run'].append(dirpath)
        if os.path.basename(dirpath) == split_tag and {'labeled.txt', 'unlabeled.txt', 'split_info.json'} <= files:
            hits['part'].append(dirpath)
        if 'design.txt' in files:
            hits['design'].append(os.path.join(dirpath, 'design.txt'))
        dirnames[:] = [] if depth >= MAX_DEPTH else sorted(d for d in dirnames if d not in PRUNE)
    for k in hits:
        hits[k] = sorted(hits[k])
    return hits


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--search_root', default='/kaggle/input')
    p.add_argument('--split_tag', default='1_8_s0')
    p.add_argument('--b_rel', default='mt_none/it20000/seed0')
    p.add_argument('--report', default='/kaggle/working/dawf_inputs.json')
    p.add_argument('--design_out', default='/kaggle/working/dawf_lists')
    p.add_argument('--data_root', default='')
    p.add_argument('--pretrained', default='')
    p.add_argument('--b_run_dir', default='')
    p.add_argument('--b_part_dir', default='')
    p.add_argument('--design_list', default='')
    p.add_argument('--labeled_md5', default=LABELED_MD5)
    p.add_argument('--unlabeled_md5', default=UNLABELED_MD5)
    p.add_argument('--design_md5', default=DESIGN_MD5)
    p.add_argument('--allow_md5_mismatch', action='store_true', help='fake-data tests only')
    a = p.parse_args()

    errors, warnings = [], []
    md5_errors = []
    need_search = not all([a.data_root, a.pretrained, a.b_run_dir, a.b_part_dir, a.design_list])
    hits = walk(a.search_root, a.split_tag, a.b_rel) if need_search else {k: [] for k in
                                                                           ('data_root', 'pth', 'b_run', 'part',
                                                                            'design')}
    if need_search:
        log('search root %s: %s' % (a.search_root, {k: len(v) for k, v in hits.items()}))

    # ---- pretrained
    pth = a.pretrained
    if not pth:
        pref = [h for h in hits['pth'] if 'model_lab' in norm(h) or 'model-lab' in norm(h)]
        pth = (pref or hits['pth'] or [''])[0]
    if not pth or not os.path.isfile(pth):
        errors.append('resnet101.pth not found (add the Kaggle dataset model_lab) / khong tim thay resnet101.pth '
                      '(them dataset model_lab)')

    # ---- B run dir
    b_run = a.b_run_dir
    if not b_run:
        cands = hits['b_run']
        if not cands:
            errors.append('B run dir */exp/oem_mt/%s/%s not found (add the output of notebook arbiter-baseline2) '
                          '/ khong tim thay thu muc run B' % (a.split_tag, a.b_rel))
        else:
            distinct = {md5_file(os.path.join(c, 'config.json')) for c in cands}
            if len(distinct) > 1:
                errors.append('several different B run dirs (config.json differ), pass --b_run_dir / nhieu run B '
                              'khac nhau: %s' % cands)
            b_run = cands[0]
            if len(cands) > 1:
                log('B run dir: %d identical copies, using %s' % (len(cands), b_run))
    b_cfg = read_json(os.path.join(b_run, 'config.json')) if b_run else {}

    # ---- B partitions
    part = a.b_part_dir
    if not part:
        if b_run and '/exp/oem_mt/' in norm(b_run):
            guess = os.path.join(norm(b_run).split('/exp/oem_mt/')[0], 'partitions', 'oem', a.split_tag)
            if os.path.isfile(os.path.join(guess, 'labeled.txt')):
                part = guess
        if not part:
            good = [c for c in hits['part'] if md5_file(os.path.join(c, 'labeled.txt')) == a.labeled_md5 and
                    md5_file(os.path.join(c, 'unlabeled.txt')) == a.unlabeled_md5]
            part = (good or hits['part'] or [''])[0]
    lab_l = os.path.join(part, 'labeled.txt') if part else ''
    unl_l = os.path.join(part, 'unlabeled.txt') if part else ''
    val_l = os.path.join(os.path.dirname(os.path.normpath(part)), 'val.txt') if part else ''
    info_p = os.path.join(part, 'split_info.json') if part else ''
    for name, f in (('labeled.txt', lab_l), ('unlabeled.txt', unl_l), ('val.txt', val_l)):
        if not f or not os.path.isfile(f):
            errors.append('%s of B not found (%s) / khong tim thay %s cua B' % (name, f or 'no partitions dir', name))
    info = read_json(info_p) if info_p else {}

    # ---- md5 of the split
    md5 = {}
    flags = {'LABELED_MD5_OK': 0, 'UNLABELED_MD5_OK': 0, 'VAL_MD5_OK': 0, 'DESIGN_MD5_OK': 0}
    if not errors:
        md5 = {'labeled': md5_file(lab_l), 'unlabeled': md5_file(unl_l), 'val': md5_file(val_l)}
        exp_val = {k: v for k, v in (('config.json', b_cfg.get('val_md5')), ('split_info.json', info.get('val_md5')))
                   if v}
        flags['LABELED_MD5_OK'] = int(md5['labeled'] == a.labeled_md5)
        flags['UNLABELED_MD5_OK'] = int(md5['unlabeled'] == a.unlabeled_md5)
        flags['VAL_MD5_OK'] = int(bool(exp_val) and all(v == md5['val'] for v in exp_val.values()))
        if not flags['LABELED_MD5_OK']:
            md5_errors.append('md5 labeled.txt = %s, expected %s' % (md5['labeled'], a.labeled_md5))
        if not flags['UNLABELED_MD5_OK']:
            md5_errors.append('md5 unlabeled.txt = %s, expected %s' % (md5['unlabeled'], a.unlabeled_md5))
        if not exp_val:
            md5_errors.append('no val_md5 recorded by B (config.json / split_info.json): cannot verify val.txt')
        elif not flags['VAL_MD5_OK']:
            md5_errors.append('md5 val.txt = %s, B recorded %s' % (md5['val'], exp_val))
        for k, src in (('labeled_md5', b_cfg), ('unlabeled_md5', b_cfg), ('labeled_md5', info),
                       ('unlabeled_md5', info)):
            if src.get(k) and src[k] != md5[k.split('_')[0]]:
                md5_errors.append('%s recorded by B (%s) differs from the list file (%s)'
                                  % (k, src[k], md5[k.split('_')[0]]))

    # ---- data root
    data_root = a.data_root
    if not data_root and not errors:
        rec = info.get('data_root') or b_cfg.get('data_root')
        if rec and is_data_root(rec):
            data_root = rec
        else:
            cands = hits['data_root']
            if len(cands) > 1 and lab_l:
                first = open(lab_l, encoding='utf-8').readline().split()[0]
                cands = [c for c in cands if os.path.exists(os.path.join(c, first))] or cands
            if len(cands) == 1:
                data_root = cands[0]
            elif not cands:
                errors.append('OEM data root (images/{train,val}, label/{train,val}) not found / khong tim thay '
                              'du lieu OpenEarthMap')
            else:
                errors.append('several OEM data roots, pass --data_root / nhieu thu muc du lieu: %s' % cands)
    if data_root and not errors:
        missing = []
        for f in (lab_l, unl_l, val_l):
            for ln in open(f, encoding='utf-8'):
                if ln.strip() and not os.path.exists(os.path.join(data_root, ln.split()[0])):
                    missing.append(ln.split()[0])
        if missing:
            errors.append('%d listed images missing under %s, e.g. %s / thieu anh' % (len(missing), data_root,
                                                                                    missing[:3]))

    # ---- design.txt
    design, design_src, design_md5 = a.design_list, 'given', ''
    if not errors:
        if not design:
            good = [h for h in hits['design'] if os.path.basename(os.path.dirname(h)) != 'confirm' and
                    md5_file(h) == a.design_md5]
            bad = [h for h in hits['design'] if h not in good]
            if bad:
                warnings.append('design.txt with another md5 ignored: %s' % bad)
            if good:
                design, design_src = good[0], 'input'
        if not design:
            try:
                design, design_md5 = make_design(unl_l, a.design_out)
                design_src = 'rebuilt'
            except (OSError, ValueError) as e:
                errors.append('cannot rebuild design.txt: %s' % e)
        if design:
            design_md5 = md5_file(design)
            flags['DESIGN_MD5_OK'] = int(design_md5 == a.design_md5)
            if not flags['DESIGN_MD5_OK']:
                md5_errors.append('md5 design.txt = %s, expected %s (%s)' % (design_md5, a.design_md5, design))
            uids = {ln.split()[0] for ln in open(unl_l, encoding='utf-8') if ln.strip()}
            dids = [ln.split()[0] for ln in open(design, encoding='utf-8') if ln.strip()]
            if not set(dids) <= uids or len(dids) != len(uids) // 2:
                errors.append('design.txt is not the first half of unlabeled.txt (%d lines, %d unlabeled)'
                              % (len(dids), len(uids)))

    if md5_errors:
        if a.allow_md5_mismatch:
            warnings += ['(allow_md5_mismatch) ' + m for m in md5_errors]
        else:
            errors += md5_errors

    out = {'DATA_ROOT': data_root, 'PRETRAINED': pth, 'B_RUN_DIR': b_run, 'B_PART_DIR': part,
           'LABELED_LIST': lab_l, 'UNLABELED_LIST': unl_l, 'VAL_LIST': val_l, 'SPLIT_INFO': info_p,
           'DESIGN_LIST': design, 'DESIGN_SOURCE': design_src}
    out = {k: norm(v) for k, v in out.items()}
    out.update({k: str(v) for k, v in flags.items()})
    report = {'ok': not errors, 'errors': errors, 'warnings': warnings, 'values': out, 'md5': md5,
              'design_md5': design_md5, 'search_root': a.search_root, 'candidates': {k: [norm(x) for x in v]
                                                                                       for k, v in hits.items()},
              'allow_md5_mismatch': a.allow_md5_mismatch}
    if a.report:
        os.makedirs(os.path.dirname(os.path.abspath(a.report)), exist_ok=True)
        with open(a.report, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2)
    for w in warnings:
        log('WARNING: ' + w)
    if errors:
        for e in errors:
            log('ERROR: ' + e)
        log('LOI: thieu input hoac md5 khac -> DUNG LAI va hoi Huan (spec muc 10). Khong chay train.\n'
            '[find_inputs] ERROR: missing input or md5 mismatch -> STOP and ask Huan (spec section 10). Not training.')
        sys.exit(2)
    for k, v in out.items():
        log('%-16s %s' % (k, v))
    out['INPUTS_REPORT'] = norm(a.report)
    for k, v in out.items():
        print('%s=%s' % (k, shlex.quote(v or '')))


if __name__ == '__main__':
    main()
