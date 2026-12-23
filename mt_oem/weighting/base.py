"""[new code] The weight_fn socket (spec 4.1) and its registry.

    w = weight_fn(y_hat, conf, m_host, meta, gt=None)  -> (B, H, W) float >= 0

    y_hat  (B,H,W) long   host (teacher) pseudo-label on the CutMix-ed crop
    conf   (B,H,W) float  host confidence kappa = max softmax, CutMix-ed
    m_host (B,H,W) float  1[kappa >= tau], CutMix-ed
    meta   dict           per-sample geometry (id, scale, crop, flip, CutMix box, mix source); see oem_dataset.py
    gt     (B,H,W) long   hidden ground truth, CutMix-ed; ONLY for weightings with needs_gt = True

The training loop calls `apply_weight_fn`, which also forces w = 0 on padding pixels and validates the output.
A new weighting (e.g. a frozen arbiter) is a new module in mt_oem/weighting/ decorated with @register('name');
nothing in mt_oem/engine changes. The label used by the loss is always y_hat: a weight_fn can only re-weight.
"""
import torch

_REGISTRY = {}


def register(name, needs_gt=False, version='1'):
    def deco(fn):
        if name in _REGISTRY:
            raise KeyError('weight_fn %r registered twice' % name)
        fn.weight_name, fn.needs_gt, fn.version = name, bool(needs_gt), str(version)
        _REGISTRY[name] = fn
        return fn
    return deco


def get_weight_fn(name):
    _load_builtin()
    if name not in _REGISTRY:
        raise KeyError('unknown weight_fn / ORACLE %r (known: %s)' % (name, ', '.join(sorted(_REGISTRY))))
    return _REGISTRY[name]


def available():
    _load_builtin()
    return sorted(_REGISTRY)


def _load_builtin():
    # import side effect: registration
    from mt_oem.weighting import host, oracles  # noqa: F401


def apply_weight_fn(weight_fn, y_hat, conf, m_host, meta, pad, gt=None):
    """Call the socket, then w = 0 on padding (spec 4.1) and sanity checks. pad: (B,H,W) bool."""
    if weight_fn.needs_gt:
        assert gt is not None, 'weight_fn %r needs the hidden GT' % weight_fn.weight_name
    else:
        assert gt is None, 'weight_fn %r must not receive the hidden GT' % weight_fn.weight_name
    w = weight_fn(y_hat, conf, m_host, meta, gt=gt) if weight_fn.needs_gt else \
        weight_fn(y_hat, conf, m_host, meta)
    if w.shape != y_hat.shape:
        raise ValueError('weight_fn %r returned shape %s, expected %s' % (weight_fn.weight_name, tuple(w.shape),
                                                                         tuple(y_hat.shape)))
    w = w.float()
    if bool((w < 0).any()) or not bool(torch.isfinite(w).all()):
        raise ValueError('weight_fn %r returned negative or non-finite weights' % weight_fn.weight_name)
    return w.masked_fill(pad, 0.0)
