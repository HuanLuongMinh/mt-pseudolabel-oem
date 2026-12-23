"""Spec 8 item 10 (model + pretrained loading), need_fp branch disabled, item 9 (model cost on CPU)."""
import inspect
import os
import sys

import pytest
import torch
import torch.nn as nn

from mt_oem.cost import model_cost
from mt_oem.models import build_model, param_groups
from mt_oem.models.deeplabv3plus import DeepLabV3Plus
from mt_oem.models.resnet import PretrainedMismatch, load_pretrained_backbone, resnet101


def test_pretrained_fake_deep_stem_matches_100(fake_root, capsys):
    m = resnet101(pretrained=None, replace_stride_with_dilation=[False, False, True])
    rep = load_pretrained_backbone(m, os.path.join(fake_root, 'model_lab', 'resnet101.pth'))
    assert rep['match_ratio'] == 1.0 and rep['n_matched'] == rep['n_model_keys']
    assert not rep['missing'] and not rep['unexpected'] and not rep['wrong_shape']    # fc.* ignored


def test_pretrained_without_num_batches_tracked_accepted(fake_root):
    """The real resnet101.pth has no BatchNorm num_batches_tracked (106 of 636 keys): must still match 100%."""
    m = resnet101(pretrained=None, replace_stride_with_dilation=[False, False, True])
    rep = load_pretrained_backbone(m, os.path.join(fake_root, 'model_lab_old_style', 'resnet101.pth'))
    assert rep['match_ratio'] == 1.0 and not rep['missing'] and rep['deep_stem_matched']
    sd = torch.load(os.path.join(fake_root, 'model_lab_old_style', 'resnet101.pth'))
    assert torch.equal(m.state_dict()['layer4.2.conv3.weight'], sd['layer4.2.conv3.weight'])   # really loaded


@pytest.mark.parametrize('bad', ['torchvision.pth', 'no_stem_no_layer4.pth'])
def test_pretrained_wrong_checkpoint_rejected(fake_root, bad):
    m = resnet101(pretrained=None, replace_stride_with_dilation=[False, False, True])
    with pytest.raises(PretrainedMismatch):
        load_pretrained_backbone(m, os.path.join(fake_root, 'bad_weights', bad))


def test_check_pretrained_cli(fake_root):
    import subprocess
    ok = subprocess.run([sys.executable, 'tools/check_pretrained.py', '--path',
                         os.path.join(fake_root, 'model_lab', 'resnet101.pth')], capture_output=True, text=True)
    assert ok.returncode == 0 and '100.0%' in ok.stdout
    bad = subprocess.run([sys.executable, 'tools/check_pretrained.py', '--path',
                          os.path.join(fake_root, 'bad_weights', 'torchvision.pth')], capture_output=True, text=True)
    assert bad.returncode == 2 and 'REJECTED' in bad.stdout


def test_deeplab_output_shape_and_os16():
    model = build_model('deeplabv3plus_r101', nclass=8).eval()
    with torch.no_grad():
        out = model(torch.zeros(1, 3, 512, 512))
        feats = model.backbone.base_forward(torch.zeros(1, 3, 512, 512))
    assert out.shape == (1, 8, 512, 512)
    assert feats[0].shape[-1] == 512 // 4                       # c1: stride 4
    assert feats[-1].shape[-1] == 512 // 16                     # c4: output stride 16 (dilated layer4)
    assert [m.dilation for m in model.head.modules() if isinstance(m, nn.Conv2d) and m.kernel_size == (3, 3)] \
        == [(6, 6), (12, 12), (18, 18)]


def test_need_fp_branch_is_gone():
    assert 'need_fp' not in inspect.signature(DeepLabV3Plus.forward).parameters
    model = build_model('deeplabv3plus_r50', nclass=8).eval()
    assert not any(isinstance(m, (nn.Dropout, nn.Dropout2d)) for m in model.modules())
    with pytest.raises(TypeError):
        model(torch.zeros(1, 3, 64, 64), need_fp=True)
    src = inspect.getsource(DeepLabV3Plus)
    assert 'Dropout2d' not in src and 'out_fp' not in src


def test_param_groups_backbone_x1_head_x10():
    model = build_model('deeplabv3plus_r50', nclass=8)
    g = param_groups(model, 0.001, 1.0, 10.0)
    assert g[0]['lr'] == pytest.approx(0.001) and g[1]['lr'] == pytest.approx(0.01)
    n = sum(p.numel() for p in model.parameters())
    assert sum(p.numel() for grp in g for p in grp['params']) == n


# ---- 8.9 model cost on CPU ------------------------------------------------------------------
def test_model_cost_cpu_without_fvcore(monkeypatch):
    import builtins
    real = builtins.__import__

    def fake_import(name, *a, **k):
        if name.startswith('fvcore'):
            raise ImportError('simulated: fvcore missing')
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, '__import__', fake_import)
    model = build_model('deeplabv3plus_r50', nclass=8)
    cost = model_cost.measure(model, torch.device('cpu'), sizes=(64,), arch='deeplabv3plus_r50')
    assert cost['params_total'] == sum(p.numel() for p in model.parameters())
    assert cost['params_trainable'] == cost['params_total']
    assert cost['gmacs']['64']['gmacs'] is None and 'fvcore' in cost['gmacs']['64']['reason']
    assert cost['fps']['64']['fps'] is None                     # GPU only


def test_model_cost_cpu_with_fvcore():
    pytest.importorskip('fvcore')
    model = build_model('deeplabv3plus_r50', nclass=8)
    cost = model_cost.measure(model, torch.device('cpu'), sizes=(64,), arch='deeplabv3plus_r50')
    assert cost['gmacs']['64']['gmacs'] > 0
    assert 'MACs' in cost['gmacs']['64']['unit']
    assert isinstance(cost['gmacs']['64']['ops_not_counted'], dict)
