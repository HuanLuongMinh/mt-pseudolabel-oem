# Copyright (c) 2022 Lihe Yang
# SPDX-License-Identifier: MIT
#
# Based on UniMatch (https://github.com/LiheYoung/UniMatch, commit 0324f3dd4a22128105a5eb135d2586c0bb3cc647),
# file dataset/transform.py, under the MIT License (full text: third_party/UniMatch_LICENSE):
#
#   Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
#   documentation files (the "Software"), to deal in the Software without restriction, including without limitation
#   the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and
#   to permit persons to whom the Software is furnished to do so, subject to the following conditions:
#   The above copyright notice and this permission notice shall be included in all copies or substantial portions
#   of the Software.
#   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
#   THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
#   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
#   CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
#   IN THE SOFTWARE.
#
# Modifications for mt_oem_arbiter (see PROVENANCE.md):
#   - resize / crop / hflip take a LIST of masks (each with its own padding fill value) so that the padding mask and,
#     for oracle runs only, the hidden ground truth follow exactly the same geometry as the image; they also return
#     the geometry (scale, resized size, crop origin, padding, flip) used to build the per-sample `meta`.
#   - obtain_cutmix_box: default p = 1.0 (spec 2.2; UniMatch default p = 0.5) and also returns the box (y, x, h, w).
#   - strong_color (new): the colour part of the strong view with the spec 2.2 values (ColorJitter(0.5,0.5,0.5,0.25)
#     p=0.8, RandomGrayscale p=0.2, blur p=0.5). UniMatch builds the same three operations inside dataset/semi.py,
#     which is not used here.
#   - crop_to_orig (new): maps a pixel of the final crop back to the original image (for meta / future arbiters).
#   normalize and blur are unchanged; the random draws use the same calls as UniMatch.
import math
import random

import numpy as np
from PIL import Image, ImageOps, ImageFilter
import torch
from torchvision import transforms


def crop(img, masks, size, fills):
    """Pad right/bottom up to `size`, then a random size x size crop (same window for img and every mask).
    Returns img, masks, (x, y) crop origin in the padded/resized image, (padw, padh)."""
    w, h = img.size
    padw = size - w if w < size else 0
    padh = size - h if h < size else 0
    img = ImageOps.expand(img, border=(0, 0, padw, padh), fill=0)
    masks = [ImageOps.expand(m, border=(0, 0, padw, padh), fill=f) for m, f in zip(masks, fills)]

    w, h = img.size
    x = random.randint(0, w - size)
    y = random.randint(0, h - size)
    img = img.crop((x, y, x + size, y + size))
    masks = [m.crop((x, y, x + size, y + size)) for m in masks]

    return img, masks, (x, y), (padw, padh)


def hflip(img, masks, p=0.5):
    flipped = random.random() < p
    if flipped:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
        masks = [m.transpose(Image.FLIP_LEFT_RIGHT) for m in masks]
    return img, masks, flipped


def normalize(img, mask=None):
    img = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])(img)
    if mask is not None:
        mask = torch.from_numpy(np.array(mask)).long()
        return img, mask
    return img


def resize(img, masks, ratio_range):
    """Random long side in [ratio_range] x the original long side (bilinear image, nearest masks).
    Returns img, masks, (ow, oh) new size."""
    w, h = img.size
    long_side = random.randint(int(max(h, w) * ratio_range[0]), int(max(h, w) * ratio_range[1]))

    if h > w:
        oh = long_side
        ow = int(1.0 * w * long_side / h + 0.5)
    else:
        ow = long_side
        oh = int(1.0 * h * long_side / w + 0.5)

    img = img.resize((ow, oh), Image.BILINEAR)
    masks = [m.resize((ow, oh), Image.NEAREST) for m in masks]
    return img, masks, (ow, oh)


def blur(img, p=0.5):
    if random.random() < p:
        sigma = np.random.uniform(0.1, 2.0)
        img = img.filter(ImageFilter.GaussianBlur(radius=sigma))
    return img


def strong_color(img, jitter=(0.5, 0.5, 0.5, 0.25), p_jitter=0.8, p_gray=0.2, p_blur=0.5):
    """Colour-only strong augmentation of the weak crop (no geometric change), spec 2.2."""
    if random.random() < p_jitter:
        img = transforms.ColorJitter(*jitter)(img)
    img = transforms.RandomGrayscale(p=p_gray)(img)
    img = blur(img, p=p_blur)
    return img


def obtain_cutmix_box(img_size, p=1.0, size_min=0.02, size_max=0.4, ratio_1=0.3, ratio_2=1/0.3):
    """Returns (mask HxW float {0,1}, box (y, x, h, w) or None)."""
    mask = torch.zeros(img_size, img_size)
    if random.random() > p:
        return mask, None

    size = np.random.uniform(size_min, size_max) * img_size * img_size
    while True:
        ratio = np.random.uniform(ratio_1, ratio_2)
        cutmix_w = int(np.sqrt(size / ratio))
        cutmix_h = int(np.sqrt(size * ratio))
        x = np.random.randint(0, img_size)
        y = np.random.randint(0, img_size)

        if x + cutmix_w <= img_size and y + cutmix_h <= img_size:
            break

    mask[y:y + cutmix_h, x:x + cutmix_w] = 1

    return mask, (y, x, cutmix_h, cutmix_w)


def crop_to_orig(r, c, meta):
    """[new] Map pixel (r, c) of the final crop to (row, col) in the ORIGINAL image, or None for padding.

    meta: orig_h, orig_w, res_h, res_w (size after the random resize), crop_x, crop_y, flip, crop_size.
    Inverse of: resize (PIL NEAREST: src = floor((dst + 0.5) * src_size / dst_size)) -> pad/crop -> hflip.
    For bilinear image pixels this gives the nearest source pixel.
    """
    S = int(meta['crop_size'])
    cc = S - 1 - c if bool(meta['flip']) else c
    yr, xr = r + int(meta['crop_y']), cc + int(meta['crop_x'])
    if yr >= int(meta['res_h']) or xr >= int(meta['res_w']):
        return None
    row = int(math.floor((yr + 0.5) * int(meta['orig_h']) / int(meta['res_h'])))
    col = int(math.floor((xr + 0.5) * int(meta['orig_w']) / int(meta['res_w'])))
    return min(row, int(meta['orig_h']) - 1), min(col, int(meta['orig_w']) - 1)
