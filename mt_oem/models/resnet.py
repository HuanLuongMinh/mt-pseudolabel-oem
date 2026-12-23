# Copyright (c) 2022 Lihe Yang
# SPDX-License-Identifier: MIT
#
# Taken from UniMatch (https://github.com/LiheYoung/UniMatch, commit 0324f3dd4a22128105a5eb135d2586c0bb3cc647),
# file model/backbone/resnet.py, under the MIT License (full text: third_party/UniMatch_LICENSE):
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
#   - pretrained loading: explicit path instead of the hard-coded "pretrained/<arch>.pth", and a key-match report
#     (matched / missing / unexpected / wrong shape) that rejects a checkpoint matching < 95% of the keys or whose
#     deep stem does not match (a torchvision ResNet matches ~97% of the keys but not the stem)
#     (new code: load_pretrained_backbone, PretrainedMismatch).
#   The network definition (Bottleneck, ResNet with deep stem, _make_layer, base_forward) is unchanged.
import torch
import torch.nn as nn


__all__ = ['ResNet', 'resnet50', 'resnet101', 'load_pretrained_backbone', 'PretrainedMismatch']


def conv3x3(in_planes, out_planes, stride=1, groups=1, dilation=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=dilation, groups=groups, bias=False, dilation=dilation)


def conv1x1(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1,
                 base_width=64, dilation=1, norm_layer=None):
        super(Bottleneck, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        width = int(planes * (base_width / 64.)) * groups

        self.conv1 = conv1x1(inplanes, width)
        self.bn1 = norm_layer(width)
        self.conv2 = conv3x3(width, width, stride, groups, dilation)
        self.bn2 = norm_layer(width)
        self.conv3 = conv1x1(width, planes * self.expansion)
        self.bn3 = norm_layer(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class ResNet(nn.Module):

    def __init__(self, block, layers, zero_init_residual=False, groups=1,
                 width_per_group=64, replace_stride_with_dilation=None, norm_layer=None):
        super(ResNet, self).__init__()

        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        self._norm_layer = norm_layer

        self.inplanes = 128
        self.dilation = 1
        if replace_stride_with_dilation is None:
            replace_stride_with_dilation = [False, False, False]
        if len(replace_stride_with_dilation) != 3:
            raise ValueError("replace_stride_with_dilation should be None "
                             "or a 3-element tuple, got {}".format(replace_stride_with_dilation))
        self.groups = groups
        self.base_width = width_per_group
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1, bias=False),
            norm_layer(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=False),
            norm_layer(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False),
        )
        self.bn1 = norm_layer(self.inplanes)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2,
                                       dilate=replace_stride_with_dilation[0])
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2,
                                       dilate=replace_stride_with_dilation[1])
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2,
                                       dilate=replace_stride_with_dilation[2])

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, Bottleneck):
                    nn.init.constant_(m.bn3.weight, 0)

    def _make_layer(self, block, planes, blocks, stride=1, dilate=False):
        norm_layer = self._norm_layer
        downsample = None
        previous_dilation = self.dilation
        if dilate:
            self.dilation *= stride
            stride = 1
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride),
                norm_layer(planes * block.expansion),
            )

        layers = list()
        layers.append(block(self.inplanes, planes, stride, downsample, self.groups,
                            self.base_width, previous_dilation, norm_layer))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, groups=self.groups,
                                base_width=self.base_width, dilation=self.dilation,
                                norm_layer=norm_layer))

        return nn.Sequential(*layers)

    def base_forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        c1 = self.layer1(x)
        c2 = self.layer2(c1)
        c3 = self.layer3(c2)
        c4 = self.layer4(c3)

        return c1, c2, c3, c4


class PretrainedMismatch(RuntimeError):
    """The checkpoint does not fit this ResNet (spec 9: < 95% of the keys match -> stop)."""


def load_pretrained_backbone(model, path, min_match=0.95):
    """[new code] Load an ImageNet deep-stem checkpoint into `model` and report the key match.

    Returns a dict report. Raises PretrainedMismatch when fewer than `min_match` of the model keys are loaded
    with the right shape. Keys of the classifier head (fc.*) in the file are expected and ignored.
    """
    ck = torch.load(path, map_location='cpu', weights_only=False)
    if isinstance(ck, dict) and 'state_dict' in ck and isinstance(ck['state_dict'], dict):
        ck = ck['state_dict']
    elif isinstance(ck, dict) and 'model' in ck and isinstance(ck['model'], dict):
        ck = ck['model']
    ck = {(k[len('module.'):] if k.startswith('module.') else k): v for k, v in ck.items()}
    # BatchNorm `num_batches_tracked` are step counters, not weights; ImageNet checkpoints saved with old PyTorch
    # (e.g. the UniMatch resnet101.pth) do not contain them: 106 of the 636 ResNet-101 keys. Not counted.
    own = {k: v for k, v in model.state_dict().items() if not k.endswith('num_batches_tracked')}
    ck = {k: v for k, v in ck.items() if not k.endswith('num_batches_tracked')}
    matched, wrong_shape = [], []
    for k, v in own.items():
        if k in ck:
            (matched if tuple(ck[k].shape) == tuple(v.shape) else wrong_shape).append(k)
    missing = [k for k in own if k not in ck]
    unexpected = [k for k in ck if k not in own and not k.startswith('fc.')]
    ratio = len(matched) / max(len(own), 1)
    report = {'path': path, 'n_model_keys': len(own), 'n_file_keys': len(ck), 'n_matched': len(matched),
              'match_ratio': ratio, 'missing': missing, 'unexpected': unexpected, 'wrong_shape': wrong_shape,
              'min_match': min_match}
    report['deep_stem_matched'] = all(k in set(matched) for k in own if k.startswith(('conv1.', 'bn1.')))
    if not report['deep_stem_matched']:
        # a torchvision ResNet-101 matches ~97% of the keys by name/shape, but its 7x7 stem does not fit the deep
        # stem: accepting it would silently leave the stem random. Stricter than the 95% rule on purpose.
        raise PretrainedMismatch(
            'pretrained %s does not contain the deep stem (conv1.0/3/6, bn1; %d/%d keys matched overall, wrong '
            'shape e.g. %s, missing e.g. %s): it looks like a torchvision ResNet. Use the deep-stem resnet101.pth '
            'linked in the UniMatch README.' % (path, len(matched), len(own), wrong_shape[:3], missing[:3]))
    if ratio < min_match:
        raise PretrainedMismatch(
            'pretrained %s matches only %d/%d keys (%.1f%% < %.0f%%); missing %d (e.g. %s), wrong shape %d (e.g. %s), '
            'unexpected %d (e.g. %s). Expected the deep-stem ResNet checkpoint linked in the UniMatch README.'
            % (path, len(matched), len(own), 100 * ratio, 100 * min_match, len(missing), missing[:5],
               len(wrong_shape), wrong_shape[:5], len(unexpected), unexpected[:5]))
    model.load_state_dict({k: ck[k] for k in matched}, strict=False)
    return report


def _resnet(arch, block, layers, pretrained, **kwargs):
    # modified: `pretrained` is a file path (or None/False) instead of a flag + hard-coded path
    model = ResNet(block, layers, **kwargs)
    model.pretrained_report = None
    if pretrained:
        model.pretrained_report = load_pretrained_backbone(model, pretrained)
    return model


def resnet50(pretrained=None, **kwargs):
    return _resnet('resnet50', Bottleneck, [3, 4, 6, 3], pretrained, **kwargs)


def resnet101(pretrained=None, **kwargs):
    return _resnet('resnet101', Bottleneck, [3, 4, 23, 3], pretrained, **kwargs)
