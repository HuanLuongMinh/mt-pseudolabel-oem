"""[new code] Data-leak checks run at the start of every DAWF / TAU080 run (DESIGN.md luat 5, spec 2.4 / 6 / 10).

    from mt_dawf.leakcheck import run_leak_checks
    report = run_leak_checks(ns)   # ns: data_root, labeled_list, unlabeled_list, val_list, probe_list
                                   # optional: design_list, expect_counts ('287/2016/384' | (287,2016,384) | '' | None)

Checks (any failure raises LeakCheckError; the run must stop, spec 10):
- no argument (any string attribute of ns) and no list refers to a file named confirm.txt;
- no duplicate image inside a list; labeled / unlabeled / val pairwise disjoint by image id (basename); an id shared
  by files in different folders is a leak unless both image files exist and differ in content (fake test data reuse
  <city>_<k>.tif names in train/ and val/; such pairs are listed in 'name_collisions_different_files');
- counts = expect_counts (default 287 / 2016 / 384 = CCVC 1/8 split; '' or 'none' disables, fake-data tests only);
- every image of the three lists exists under data_root (existence only, no file is opened);
- probe list (if given): non empty, no duplicate, subset of unlabeled, disjoint from labeled and val, and when
  design_list is given: subset of design.txt and equal to its first lines (so it never touches the confirm half).
Returns a JSON-able dict to embed into config.json ('leak_check').

Hidden-GT counter of B (mt_oem/data/oem_dataset.py, read-only here): UNLABELED_GT_READS['n'] is incremented in
exactly one place, OEMDataset._get_train_u, once per sample and only when the dataset was built with
need_gt=True, just before the label file of the unlabeled image is read. Modes 'train_l' and 'val' read labels
WITHOUT touching the counter, so the diagnostic probe ('val' mode over 50 design images) is invisible to it; the
counter only proves that the TRAINING path never read unlabeled GT. It lives in the process that calls
__getitem__: with num_workers > 0 the increments happen in worker processes and the main-process value stays 0 even
if GT were read. Use gt_reads_snapshot / assert_no_new_gt_reads with num_workers=0 (tests, dry run), and
assert_train_u_safe(ds_u) (structural: need_gt False) in the real run.
"""
import hashlib
import os

LABELED_MD5 = '558e4e14c227d11a314eac1e4311a477'      # ../Offline/daw_offline/splits.py
UNLABELED_MD5 = 'ccf98102f63835a1874faba62f7ec544'    # ../Offline/daw_offline/splits.py
DESIGN_MD5 = '313a5d98e2e83a57ec1d9551ef8b03f6'       # spec 6 / run.log of the offline run
EXPECT_COUNTS = (287, 2016, 384)                      # labeled / unlabeled / val, CCVC 1/8 split (B spec 1.1)
FORBIDDEN_LIST_NAMES = ('confirm.txt',)


class LeakCheckError(RuntimeError):
    pass


def md5_file(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def is_forbidden_list(path):
    return bool(path) and os.path.basename(str(path)).lower() in FORBIDDEN_LIST_NAMES


def refuse_confirm(path, what='list'):
    if is_forbidden_list(path):
        raise LeakCheckError('%s %s is confirm.txt: the confirm half of the unlabeled split must never be used '
                             '(spec 6) / KHONG duoc dung confirm.txt' % (what, path))


def read_rel(path):
    """Image column (first token) of each non-empty line of a list file."""
    refuse_confirm(path)
    with open(path, encoding='utf-8') as f:
        return [ln.split()[0] for ln in f if ln.strip()]


def list_ids(path):
    """Image ids (basenames of the image column) of a list file, in file order."""
    return [os.path.basename(r) for r in read_rel(path)]


def parse_expect(expect):
    """'287/2016/384' | (287,2016,384) | '' | 'none' | None -> tuple or None (no count check)."""
    if expect is None:
        return None
    if isinstance(expect, str):
        s = expect.strip().lower()
        if s in ('', 'none', '0', 'off'):
            return None
        return tuple(int(x) for x in s.replace(',', '/').split('/'))
    return tuple(int(x) for x in expect)


def _dups(seq):
    seen, out = set(), []
    for x in seq:
        if x in seen:
            out.append(x)
        seen.add(x)
    return out


def _overlap(rel_a, rel_b, root=None):
    """Image id = basename. Same id in both lists is a leak when the paths are equal, or (different folders, e.g.
    images/train/x.tif vs images/val/x.tif) when the two image files have identical bytes or cannot be compared.
    -> (leaking ids, ids that only share a name with different file contents)."""
    by_a, by_b = {}, {}
    for r in rel_a:
        by_a.setdefault(os.path.basename(r), set()).add(r)
    for r in rel_b:
        by_b.setdefault(os.path.basename(r), set()).add(r)
    bad, coll = [], []
    for i in sorted(set(by_a) & set(by_b)):
        if by_a[i] & by_b[i]:
            bad.append(i)
            continue
        pa, pb = sorted(by_a[i])[0], sorted(by_b[i])[0]
        fa = os.path.join(root, pa) if root else None
        fb = os.path.join(root, pb) if root else None
        if fa and fb and os.path.isfile(fa) and os.path.isfile(fb) and md5_file(fa) != md5_file(fb):
            coll.append(i)
        else:
            bad.append(i)
    return bad, coll


def run_leak_checks(args, expect='default'):
    """See module docstring. `expect` overrides args.expect_counts; 'default' -> args.expect_counts if the
    attribute exists, else EXPECT_COUNTS."""
    probs = []
    g = lambda k: getattr(args, k, None)  # noqa: E731
    if expect == 'default':
        expect = g('expect_counts') if hasattr(args, 'expect_counts') else EXPECT_COUNTS
    expect = parse_expect(expect)

    # 1. confirm.txt never referenced (any string argument, also inside lists/tuples)
    refs = []
    for k, v in sorted(vars(args).items()):
        for item in (v if isinstance(v, (list, tuple)) else [v]):
            if isinstance(item, str) and 'confirm.txt' in item.lower():
                refs.append('%s=%s' % (k, item))
    if refs:
        raise LeakCheckError('confirm.txt referenced by the run arguments: %s (spec 6) / tham so tro toi confirm.txt'
                             % refs)

    lists = {k: g(k + '_list') for k in ('labeled', 'unlabeled', 'val')}
    for k, p in lists.items():
        if not p or not os.path.isfile(p):
            raise LeakCheckError('%s_list missing: %s' % (k, p))
    rel = {k: read_rel(p) for k, p in lists.items()}
    ids = {k: [os.path.basename(r) for r in v] for k, v in rel.items()}

    # 2. duplicates, pairwise disjointness by id and by path
    for k in ids:
        d = _dups(ids[k])
        if d:
            probs.append('%s list has %d duplicate ids, e.g. %s' % (k, len(d), d[:5]))
    root = g('data_root')
    overlaps, name_collisions = {}, {}
    for a, b in (('labeled', 'unlabeled'), ('labeled', 'val'), ('unlabeled', 'val')):
        bad, coll = _overlap(rel[a], rel[b], root)
        overlaps['%s&%s' % (a, b)] = len(bad)
        if coll:
            name_collisions['%s&%s' % (a, b)] = coll
        if bad:
            probs.append('%s and %s overlap: %d ids, e.g. %s' % (a, b, len(bad), bad[:5]))

    # 3. counts
    counts = tuple(len(ids[k]) for k in ('labeled', 'unlabeled', 'val'))
    if expect is not None and counts != tuple(expect):
        probs.append('counts labeled/unlabeled/val = %s, expected %s' % (counts, tuple(expect)))

    # 4. images exist under data_root (existence only)
    missing = []
    if root:
        for k in rel:
            missing += [r for r in rel[k] if not os.path.exists(os.path.join(root, r))]
        if missing:
            probs.append('%d listed images missing under data_root %s, e.g. %s' % (len(missing), root, missing[:5]))

    # 5. probe
    probe_rep = None
    probe = g('probe_list')
    if probe:
        refuse_confirm(probe, 'probe_list')
        pids = list_ids(probe)
        probe_rep = {'path': probe, 'n': len(pids), 'md5': md5_file(probe)}
        if not pids:
            probs.append('probe list %s is empty' % probe)
        if _dups(pids):
            probs.append('probe list has duplicates: %s' % _dups(pids)[:5])
        not_u = sorted(set(pids) - set(ids['unlabeled']))
        if not_u:
            probs.append('probe images not in unlabeled list: %s' % not_u[:5])
        prel = read_rel(probe)
        for k in ('labeled', 'val'):
            bad, _ = _overlap(prel, rel[k], root)
            if bad:
                probs.append('probe overlaps %s: %s' % (k, bad[:5]))
        design = g('design_list')
        if design:
            refuse_confirm(design, 'design_list')
            dids = list_ids(design)
            probe_rep.update({'design_list': design, 'design_md5': md5_file(design), 'design_n': len(dids)})
            if dids[:len(pids)] != pids:
                probs.append('probe list is not the first %d lines of design.txt' % len(pids))
            if not set(dids) <= set(ids['unlabeled']):
                probs.append('design.txt is not a subset of unlabeled.txt')
    if probs:
        raise LeakCheckError('data-leak check failed (spec 10: stop and ask Huan / dung lai va hoi Huan):\n  - '
                             + '\n  - '.join(probs))
    md5 = {k: md5_file(p) for k, p in lists.items()}
    return {
        'ok': True,
        'counts': {'labeled': counts[0], 'unlabeled': counts[1], 'val': counts[2]},
        'expect_counts': list(expect) if expect is not None else None,
        'overlaps': overlaps,
        'name_collisions_different_files': name_collisions,
        'md5': md5,
        'md5_matches_offline': {'labeled': md5['labeled'] == LABELED_MD5,
                                'unlabeled': md5['unlabeled'] == UNLABELED_MD5},
        'probe': probe_rep,
        'confirm_referenced': False,
        'unlabeled_gt_reads_at_start': gt_reads_snapshot(),
        'gt_counter_note': 'UNLABELED_GT_READS counts only train_u reads with need_gt=True in this process; '
                           'probe (val mode) reads are not counted',
    }


# ---- hidden-GT counter of B -------------------------------------------------------------------------------------
def gt_reads_snapshot():
    """Current value of mt_oem.data.oem_dataset.UNLABELED_GT_READS['n'] (this process only)."""
    from mt_oem.data.oem_dataset import UNLABELED_GT_READS
    return int(UNLABELED_GT_READS['n'])


def assert_no_new_gt_reads(snapshot, where=''):
    """Raise if the counter grew since `snapshot`. Meaningful only with num_workers=0 (see module docstring)."""
    now = gt_reads_snapshot()
    if now != snapshot:
        raise LeakCheckError('unlabeled hidden GT read %d time(s) on the training path%s (ORACLE=none must read 0)'
                             % (now - snapshot, ' (' + where + ')' if where else ''))
    return now


def assert_train_u_safe(ds_u):
    """Structural check of the unlabeled training dataset: train_u mode, need_gt False, no confirm list."""
    if getattr(ds_u, 'mode', None) != 'train_u':
        raise LeakCheckError('unlabeled dataset mode is %r, expected train_u' % getattr(ds_u, 'mode', None))
    if getattr(ds_u, 'need_gt', True):
        raise LeakCheckError('unlabeled training dataset built with need_gt=True (hidden GT would be read)')
    return True
