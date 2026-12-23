"""[new code] Model registry, so tools/model_cost.py and later experiments (lighter students, arbiter hosts) can
build any architecture by name with the same code path.

    model = build_model('deeplabv3plus_r101', nclass=8, pretrained='pretrained/resnet101.pth')

To add an architecture: write a builder returning an nn.Module with `.backbone` (for the lr x1 group) and
forward(x) -> logits (B, nclass, H, W), then register it in ARCHS. Nothing in the training loop changes.
"""
from mt_oem.models.deeplabv3plus import DeepLabV3Plus


def _dlv3p(backbone):
    def build(nclass=8, pretrained=None, replace_stride_with_dilation=(False, False, True), dilations=(6, 12, 18)):
        return DeepLabV3Plus(backbone=backbone, nclass=nclass, pretrained=pretrained,
                             replace_stride_with_dilation=replace_stride_with_dilation, dilations=dilations)
    return build


ARCHS = {
    'deeplabv3plus_r101': _dlv3p('resnet101'),
    'deeplabv3plus_r50': _dlv3p('resnet50'),
}


def build_model(arch, **kwargs):
    if arch not in ARCHS:
        raise KeyError('unknown arch %r (known: %s)' % (arch, ', '.join(sorted(ARCHS))))
    return ARCHS[arch](**kwargs)


def param_groups(model, base_lr, lr_backbone=1.0, lr_head=10.0):
    """Backbone x lr_backbone, everything else x lr_head (spec 3: x1 / x10)."""
    bb = list(model.backbone.parameters())
    ids = {id(p) for p in bb}
    head = [p for p in model.parameters() if id(p) not in ids]
    return [{'params': bb, 'lr': base_lr * lr_backbone, 'lr_mult': lr_backbone, 'name': 'backbone'},
            {'params': head, 'lr': base_lr * lr_head, 'lr_mult': lr_head, 'name': 'head'}]
