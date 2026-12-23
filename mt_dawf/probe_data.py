"""[new code] Probe set of the diagnostics (spec 6, DESIGN.md 6): the first DIAG_N (50) lines of design.txt.

    path = probe_list(design_list, n=50, out_dir=...)          # writes <out_dir>/probe_design_first<n>.txt
    assert_probe_safe(path, unlabeled_list, labeled_list, val_list, design_list=None)
    loader = make_probe_loader(data_root, path)                # OEMDataset 'val' mode: full image + GT

The loader reads GT of unlabeled (design) images: it may ONLY be used by mt_dawf/diag.py (DESIGN.md luat 5).
It never consumes the global RNG: batch 1, shuffle False, num_workers 0, its own torch.Generator (DataLoader draws
its base seed from loader.generator), and OEMDataset.__getitem__ already saves/restores the global python / numpy /
torch RNG states around each sample (mt_oem.data.oem_dataset.local_seed). 'val' mode does not touch
UNLABELED_GT_READS (only train_u with need_gt=True does).
"""
import os

import torch
from torch.utils.data import DataLoader

from mt_dawf.leakcheck import LeakCheckError, _overlap, list_ids, read_rel, refuse_confirm


def probe_list(design_list, n=50, out_dir=None):
    """First n lines of design_list -> new file; returns its path. Fewer lines available -> all of them (fake data)."""
    refuse_confirm(design_list, 'design_list')
    with open(design_list, encoding='utf-8') as f:
        lines = [ln.rstrip('\r\n') for ln in f if ln.strip()]
    if not lines or n < 1:
        raise LeakCheckError('cannot build a probe list from %s (n=%d, %d lines)' % (design_list, n, len(lines)))
    out_dir = out_dir or os.path.dirname(os.path.abspath(design_list))
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, 'probe_design_first%d.txt' % n)
    text = '\n'.join(lines[:n]) + '\n'
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write(text)
    return path


def assert_probe_safe(probe_list_path, unlabeled_list, labeled_list, val_list, design_list=None, data_root=None):
    """probe c unlabeled, disjoint from labeled and val, not confirm.txt (and = head of design.txt if given).
    Overlap = same image id (basename); with data_root, an id shared by two different files in different folders
    is not counted (fake data); without data_root any shared id counts. Returns a dict; raises LeakCheckError."""
    for p, what in ((probe_list_path, 'probe_list'), (unlabeled_list, 'unlabeled_list'),
                    (labeled_list, 'labeled_list'), (val_list, 'val_list'), (design_list, 'design_list')):
        refuse_confirm(p, what)
    pids, prel = list_ids(probe_list_path), read_rel(probe_list_path)
    uids = set(list_ids(unlabeled_list))
    lbad, _ = _overlap(prel, read_rel(labeled_list), data_root)
    vbad, _ = _overlap(prel, read_rel(val_list), data_root)
    probs = []
    if not pids:
        probs.append('empty probe list')
    if len(set(pids)) != len(pids):
        probs.append('duplicates in probe list')
    if not set(pids) <= uids:
        probs.append('not in unlabeled: %s' % sorted(set(pids) - uids)[:5])
    if lbad:
        probs.append('in labeled: %s' % lbad[:5])
    if vbad:
        probs.append('in val: %s' % vbad[:5])
    if design_list:
        if list_ids(design_list)[:len(pids)] != pids:
            probs.append('probe is not the head of design.txt')
    if probs:
        raise LeakCheckError('unsafe probe list %s: %s' % (probe_list_path, '; '.join(probs)))
    return {'probe_list': probe_list_path, 'n': len(pids)}


def make_probe_loader(data_root, probe_list_path, seed=0, crop_size=512):
    """DataLoader over OEMDataset(data_root, 'val', probe_list_path): batch 1, no shuffle, no workers, own generator."""
    from mt_oem.data.oem_dataset import OEMDataset
    refuse_confirm(probe_list_path, 'probe_list')
    ds = OEMDataset(data_root, 'val', probe_list_path, crop_size=crop_size)
    g = torch.Generator()
    g.manual_seed(int(seed))
    return DataLoader(ds, batch_size=1, shuffle=False, num_workers=0, generator=g, drop_last=False)
