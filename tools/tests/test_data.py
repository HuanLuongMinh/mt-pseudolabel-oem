"""Spec 8 items 1, 2, 3 (no hidden GT), 5 (meta), 12 (aug) + sampler / determinism checks."""
import json
import os

import numpy as np
import pytest
import torch
from PIL import Image

from mt_oem.data import oem_dataset as od
from mt_oem.data.cities import CityParseError, build_city_table, city_of
from mt_oem.data.tif_io import oem_label_to_train, read_label
from mt_oem.data.transform import crop_to_orig


def _erode(mask, k):
    out = mask.copy()
    for _ in range(k):
        p = np.pad(out, 1, constant_values=False)
        out = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return out


def _names(path):
    return [os.path.basename(l.split()[0]) for l in open(path, encoding='utf-8') if l.strip()]


# ---- 8.1 fake data -------------------------------------------------------------------------
def test_fake_data_layout(fake_root):
    root = os.path.join(fake_root, 'oem')
    tr = sorted(os.listdir(os.path.join(root, 'images', 'train')))
    va = sorted(os.listdir(os.path.join(root, 'images', 'val')))
    assert len(tr) == 32 and len(va) == 8
    assert all(city_of(n) for n in tr + va)                       # <city>_<n>.tif
    lab = read_label(os.path.join(root, 'label', 'train', tr[1]))
    assert lab.shape == (1024, 1024) or lab.shape == (768, 768)
    assert set(np.unique(lab)) <= set(range(9))
    assert os.path.exists(os.path.join(fake_root, 'model_lab', 'resnet101.pth'))


# ---- 8.2 split + cities --------------------------------------------------------------------
def test_split_nested_and_disjoint(splits):
    l8, u8 = _names(os.path.join(splits['1_8'], 'labeled.txt')), _names(os.path.join(splits['1_8'], 'unlabeled.txt'))
    l4, u4 = _names(os.path.join(splits['1_4'], 'labeled.txt')), _names(os.path.join(splits['1_4'], 'unlabeled.txt'))
    assert len(l8) == 32 // 8 and len(l4) == 32 // 4
    assert set(l8) <= set(l4)                                     # 1/8 c 1/4
    assert not set(l8) & set(u8) and not set(l4) & set(u4)       # never both labeled and unlabeled
    assert set(l8) | set(u8) == set(l4) | set(u4)
    info = json.load(open(os.path.join(splits['1_8'], 'split_info.json')))
    assert len(info['labeled_md5']) == 32 and len(info['val_md5']) == 32


def test_city_table_seen_unseen(splits):
    l8 = _names(os.path.join(splits['1_8'], 'labeled.txt'))
    u8 = _names(os.path.join(splits['1_8'], 'unlabeled.txt'))
    val = _names(os.path.join(splits['part_root'], 'val.txt'))
    info = build_city_table(l8, u8, val)
    seen_expected = sorted({city_of(n) for n in l8})
    assert info['seen'] == seen_expected
    assert set(info['unseen']) == {city_of(n) for n in l8 + u8 + val} - set(seen_expected)
    assert info['n_val_seen'] + info['n_val_unseen'] == len(val)
    for c, row in info['table'].items():
        assert row['labeled'] == sum(city_of(n) == c for n in l8)
        assert row['val'] == sum(city_of(n) == c for n in val)
    assert info['warnings']                                       # < 10 val images per group on fake data


def test_city_parse_error():
    with pytest.raises(CityParseError):
        build_city_table(['nocity.tif'], [], [])
    assert city_of('buenos_aires_54.tif') == 'buenos_aires'


def test_expected_counts_stop(fake_root, tmp_path):
    import subprocess
    import sys
    r = subprocess.run([sys.executable, 'tools/prepare_oem.py', '--split', '1_8', '--data_root',
                        os.path.join(fake_root, 'oem'), '--part_root', str(tmp_path), '--expect',
                        '1_8=287/2016,1_4=575/1728,val=384'], capture_output=True, text=True)
    assert r.returncode == 2 and 'differ from the CCVC split' in r.stdout


# ---- 8.3 no hidden GT for ORACLE=none ------------------------------------------------------
def test_no_hidden_gt_when_oracle_none(fake_root, splits):
    od.UNLABELED_GT_READS['n'] = 0
    ds = od.OEMDataset(os.path.join(fake_root, 'oem'), 'train_u', os.path.join(splits['1_8'], 'unlabeled.txt'),
                       crop_size=256, need_gt=False)
    for k in range(4):
        s = ds[(k, 0)]
        assert 'gt' not in s
    assert od.UNLABELED_GT_READS['n'] == 0
    ds_gt = od.OEMDataset(os.path.join(fake_root, 'oem'), 'train_u', os.path.join(splits['1_8'], 'unlabeled.txt'),
                          crop_size=256, need_gt=True)
    assert 'gt' in ds_gt[(0, 0)] and od.UNLABELED_GT_READS['n'] == 1


# ---- 8.5 meta: crop pixel -> original pixel ------------------------------------------------
def test_meta_maps_back_to_original(fake_root, splits):
    ds = od.OEMDataset(os.path.join(fake_root, 'oem'), 'train_u', os.path.join(splits['1_8'], 'unlabeled.txt'),
                       crop_size=512, need_gt=True)
    rs = np.random.RandomState(0)
    checked = 0
    for k in range(6):
        for ep in (0, 3):
            s = ds[(k, ep)]
            meta = s['meta']
            orig = oem_label_to_train(read_label(os.path.join(fake_root, 'oem', ds.items[k][1])))
            gt = s['gt'].numpy()
            assert meta['flip'] in (True, False)
            for _ in range(300):
                r, c = rs.randint(0, 512, size=2)
                src = crop_to_orig(r, c, meta)
                if src is None:
                    assert bool(s['pad'][r, c]) and gt[r, c] == 255
                else:
                    assert not bool(s['pad'][r, c])
                    assert gt[r, c] == orig[src], (k, ep, r, c, src)
                    checked += 1
    assert checked > 1000


# ---- 8.12 aug: weak geometric only, strong = colour only -----------------------------------
def test_weak_aug_image_and_label_aligned(tmp_path):
    """Weak aug = geometry only: after resize/crop/flip every labeled pixel keeps the colour of its class
    (asymmetric layout, so a flip of only one of the two would be caught); padding is black + ignore."""
    raw = np.full((300, 400), 1, np.uint8)            # OEM 1 -> class 0
    raw[:, 260:] = 3                                  # OEM 3 -> class 2 (right side only: flip-sensitive)
    raw[40:140, 30:110] = 6                           # OEM 6 -> class 5 (top-left block)
    colors = {0: (10, 10, 10), 2: (200, 30, 30), 5: (30, 30, 220)}
    img = np.zeros((300, 400, 3), np.uint8)
    for cls, col in colors.items():
        img[raw == cls + 1] = col
    os.makedirs(tmp_path / 'images' / 'train')
    os.makedirs(tmp_path / 'label' / 'train')
    Image.fromarray(img).save(tmp_path / 'images' / 'train' / 'x_1.tif')
    Image.fromarray(raw).save(tmp_path / 'label' / 'train' / 'x_1.tif')
    (tmp_path / 'l.txt').write_text('images/train/x_1.tif label/train/x_1.tif\n')
    ds = od.OEMDataset(str(tmp_path), 'train_l', str(tmp_path / 'l.txt'), crop_size=256)
    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
    n_checked = 0
    for ep in range(12):
        s = ds[(0, ep)]
        im = (s['img'].numpy().transpose(1, 2, 0) * std + mean) * 255
        m = s['mask'].numpy()
        for cls, col in colors.items():
            core = _erode(m == cls, 2)                         # bilinear blends only the 1-2 px class borders
            if core.sum() > 50:
                bad = (np.abs(im[core] - np.array(col)).max(-1) >= 25).sum()
                assert bad == 0, (ep, cls, bad, core.sum())    # a misaligned flip/crop/scale would fail here
                n_checked += 1
        assert set(np.unique(m)) <= {0, 2, 5, 255}
        pad = m == 255
        if pad.any():
            assert np.abs(im[pad]).max() < 1.0                # padding: black image + ignore label
    assert n_checked >= 12


def test_strong_view_has_no_geometric_change(fake_root, splits):
    ds = od.OEMDataset(os.path.join(fake_root, 'oem'), 'train_u', os.path.join(splits['1_8'], 'unlabeled.txt'),
                       crop_size=256, strong={'jitter': (0.0, 0.0, 0.0, 0.0), 'p_jitter': 0.0, 'p_gray': 0.0,
                                              'p_blur': 0.0})
    for k in range(4):
        s = ds[(k, 1)]
        assert torch.equal(s['img_w'], s['img_s'])       # colour ops off -> identical: same crop/flip
    ds2 = od.OEMDataset(os.path.join(fake_root, 'oem'), 'train_u', os.path.join(splits['1_8'], 'unlabeled.txt'),
                        crop_size=256, strong={'jitter': (0.0, 0.0, 0.0, 0.0), 'p_jitter': 0.0, 'p_gray': 1.0,
                                               'p_blur': 0.0})
    s = ds2[(0, 1)]
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    w, g = s['img_w'] * std + mean, s['img_s'] * std + mean
    gray = 0.299 * w[0] + 0.587 * w[1] + 0.114 * w[2]          # grayscale of the SAME pixels
    assert (g[0] - gray).abs().max() < 0.02


def test_strong_values_follow_spec():
    import inspect
    from mt_oem.data.transform import obtain_cutmix_box, strong_color
    sig = inspect.signature(strong_color)
    assert sig.parameters['jitter'].default == (0.5, 0.5, 0.5, 0.25)
    assert sig.parameters['p_jitter'].default == 0.8 and sig.parameters['p_gray'].default == 0.2
    assert sig.parameters['p_blur'].default == 0.5
    assert inspect.signature(obtain_cutmix_box).parameters['p'].default == 1.0


# ---- determinism (resume) ------------------------------------------------------------------
def test_augmentation_is_function_of_seed_epoch_index(fake_root, splits):
    args = (os.path.join(fake_root, 'oem'), 'train_u', os.path.join(splits['1_8'], 'unlabeled.txt'))
    a = od.OEMDataset(*args, crop_size=256)
    b = od.OEMDataset(*args, crop_size=256)
    torch.manual_seed(123)
    s1 = a[(3, 2)]
    torch.manual_seed(999)                                # global RNG must not matter
    s2 = b[(3, 2)]
    assert torch.equal(s1['img_s'], s2['img_s']) and torch.equal(s1['cutmix'], s2['cutmix'])
    assert not torch.equal(a[(3, 2)]['img_s'], a[(3, 3)]['img_s'])
    st = torch.get_rng_state()
    a[(1, 0)]
    assert torch.equal(st, torch.get_rng_state())          # global RNG restored


def test_sampler_resume_and_sharding():
    s = od.EpochSampler(100, batch_size=2, num_replicas=2, rank=0, seed=5)
    s1 = od.EpochSampler(100, batch_size=2, num_replicas=2, rank=1, seed=5)
    s.set_epoch(3)
    s1.set_epoch(3)
    full, other = list(s), list(s1)
    assert len(full) == 50 and not {i for i, _ in full} & {i for i, _ in other}
    s.set_epoch(3, start_batch=7)
    assert list(s) == full[14:]
    s.set_epoch(4)
    assert list(s) != full
