"""[new code] OpenEarthMap datasets and a resumable distributed sampler for the mean-teacher runs.

Modes
- train_l: weak view of a labeled image -> {'img', 'mask'} (mask: 0..7, 255 ignore/padding).
- train_u: unlabeled image -> {'img_w', 'img_s', 'pad', 'cutmix', 'meta'} and, ONLY when need_gt=True (oracle
  runs), 'gt' (hidden ground truth after the same geometry). With need_gt=False the label file of an unlabeled image
  is never opened: the padding mask comes from a dummy mask padded with 254 (spec 2.3).
- val: full image -> {'img', 'mask', 'id'}.

Determinism: the sampler yields (index, epoch); every random draw of the augmentation of that sample is made under a
local seed derived from (seed, mode, epoch, index), with the global python/numpy/torch RNG states saved and restored
around it. The data stream therefore depends only on (seed, epoch, position), not on workers or on a resume.
"""
import math
import os
import random
from contextlib import contextmanager

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler

from mt_oem.data.tif_io import oem_label_to_train, read_label, read_rgb
from mt_oem.data.transform import crop, hflip, normalize, obtain_cutmix_box, resize, strong_color

PAD_VALUE = 254          # dummy-mask value marking padding of unlabeled crops
IGNORE = 255
_MODE_SALT = {'train_l': 11, 'train_u': 23, 'val': 37}

# counter of hidden-GT reads of UNLABELED images in this process (tests assert it stays 0 when ORACLE=none)
UNLABELED_GT_READS = {'n': 0}


def read_list(path):
    out = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            if line.strip():
                parts = line.split()
                out.append((parts[0], parts[1] if len(parts) > 1 else None))
    return out


@contextmanager
def local_seed(*keys):
    """Run a block with python/numpy/torch RNGs seeded from `keys`, then restore the previous global states."""
    s = np.random.SeedSequence([int(k) for k in keys]).generate_state(2)
    st_py, st_np, st_t = random.getstate(), np.random.get_state(), torch.get_rng_state()
    random.seed(int(s[0]))
    np.random.seed(int(s[1]) % (2 ** 32))
    torch.manual_seed(int(s[0]) ^ int(s[1]))
    try:
        yield
    finally:
        random.setstate(st_py)
        np.random.set_state(st_np)
        torch.set_rng_state(st_t)


class OEMDataset(Dataset):
    def __init__(self, root, mode, list_path, crop_size=512, nsample=None, need_gt=False, seed=0,
                 ratio_range=(0.5, 2.0), cutmix_p=1.0, strong=None):
        assert mode in ('train_l', 'train_u', 'val')
        self.root, self.mode, self.size, self.seed = root, mode, crop_size, seed
        self.need_gt = bool(need_gt)
        self.ratio_range, self.cutmix_p = tuple(ratio_range), cutmix_p
        self.strong = strong or {'jitter': (0.5, 0.5, 0.5, 0.25), 'p_jitter': 0.8, 'p_gray': 0.2, 'p_blur': 0.5}
        items = read_list(list_path)
        if mode == 'train_l' and nsample is not None and nsample > len(items):
            # replicate the labeled list up to the number of unlabeled images (as CCVC / UniMatch)
            items = (items * math.ceil(nsample / len(items)))[:nsample]
        self.items = items
        self.ids = [os.path.basename(a) for a, _ in items]

    def __len__(self):
        return len(self.items)

    def _path(self, rel):
        return os.path.join(self.root, rel)

    def __getitem__(self, item):
        idx, epoch = item if isinstance(item, (tuple, list)) else (item, 0)
        with local_seed(self.seed, _MODE_SALT[self.mode], epoch, idx):
            return getattr(self, '_get_' + self.mode)(idx, epoch)

    # ------------------------------------------------------------------------------------------
    def _get_val(self, idx, epoch):
        img_rel, lab_rel = self.items[idx]
        img = read_rgb(self._path(img_rel))
        mask = Image.fromarray(oem_label_to_train(read_label(self._path(lab_rel))))
        img, mask = normalize(img, mask)
        return {'img': img, 'mask': mask, 'id': self.ids[idx]}

    def _get_train_l(self, idx, epoch):
        img_rel, lab_rel = self.items[idx]
        img = read_rgb(self._path(img_rel))
        mask = Image.fromarray(oem_label_to_train(read_label(self._path(lab_rel))))
        img, (mask,), _ = resize(img, [mask], self.ratio_range)
        img, (mask,), _, _ = crop(img, [mask], self.size, [IGNORE])
        img, (mask,), _ = hflip(img, [mask], p=0.5)
        img, mask = normalize(img, mask)
        return {'img': img, 'mask': mask}

    def _get_train_u(self, idx, epoch):
        img_rel, lab_rel = self.items[idx]
        img = read_rgb(self._path(img_rel))
        w0, h0 = img.size
        masks = [Image.fromarray(np.zeros((h0, w0), dtype=np.uint8))]          # dummy mask -> padding only
        fills = [PAD_VALUE]
        if self.need_gt:
            UNLABELED_GT_READS['n'] += 1
            masks.append(Image.fromarray(oem_label_to_train(read_label(self._path(lab_rel)))))
            fills.append(IGNORE)
        img, masks, (ow, oh) = resize(img, masks, self.ratio_range)
        img, masks, (cx, cy), (pw, ph) = crop(img, masks, self.size, fills)
        img, masks, flipped = hflip(img, masks, p=0.5)

        img_s = strong_color(img.copy(), **self.strong)
        cutmix, box = obtain_cutmix_box(self.size, p=self.cutmix_p)
        pad = torch.from_numpy(np.array(masks[0]) == PAD_VALUE)
        out = {'img_w': normalize(img), 'img_s': normalize(img_s), 'pad': pad, 'cutmix': cutmix,
               'meta': {'id': self.ids[idx], 'index': idx, 'epoch': epoch, 'orig_h': h0, 'orig_w': w0,
                        'scale_y': oh / h0, 'scale_x': ow / w0, 'res_h': oh, 'res_w': ow,
                        'crop_x': cx, 'crop_y': cy, 'pad_w': pw, 'pad_h': ph, 'flip': bool(flipped),
                        'crop_size': self.size,
                        'cutmix_box': torch.tensor(box if box is not None else (-1, -1, -1, -1))}}
        if self.need_gt:
            out['gt'] = torch.from_numpy(np.array(masks[1])).long()
        else:
            assert len(masks) == 1 and 'gt' not in out, 'ORACLE=none must never create a hidden-GT tensor'
        return out


class EpochSampler(Sampler):
    """Shuffled, rank-sharded sampler yielding (index, epoch); can start mid-epoch for an exact resume.

    Per epoch: permutation from (seed, epoch) -> every rank takes a strided share -> truncated to whole batches.
    """

    def __init__(self, n, batch_size, num_replicas=1, rank=0, seed=0, shuffle=True):
        self.n, self.bs, self.nr, self.rank, self.seed, self.shuffle = n, batch_size, num_replicas, rank, seed, shuffle
        self.epoch, self.start_batch = 0, 0
        self.batches_per_epoch = (n // num_replicas) // batch_size

    def set_epoch(self, epoch, start_batch=0):
        self.epoch, self.start_batch = int(epoch), int(start_batch)

    def __iter__(self):
        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(int(np.random.SeedSequence([self.seed, self.epoch]).generate_state(1)[0]))
            perm = torch.randperm(self.n, generator=g).tolist()
        else:
            perm = list(range(self.n))
        per = self.n // self.nr
        mine = perm[self.rank: per * self.nr: self.nr][: self.batches_per_epoch * self.bs]
        for i in mine[self.start_batch * self.bs:]:
            yield (i, self.epoch)

    def __len__(self):
        return (self.batches_per_epoch - self.start_batch) * self.bs
