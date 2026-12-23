"""[new code] Model cost (spec 6, TRIAL): parameters, GMACs (fvcore), inference FPS (fp16 AMP) and peak VRAM.

GMACs: fvcore's FlopCountAnalysis counts one multiply-add as one "flop", i.e. the numbers are MACs. Ops fvcore does
not handle are listed (they are NOT counted). If fvcore is missing, gmacs = null with the reason; never an error.
FPS: batch 1, AMP fp16, 20 warm-up + 100 timed forwards with torch.cuda.synchronize(); GPU only (null on CPU).
"""
import time

import torch


def count_params(model):
    return {'params_total': int(sum(p.numel() for p in model.parameters())),
            'params_trainable': int(sum(p.numel() for p in model.parameters() if p.requires_grad))}


def gmacs(model, size, device):
    try:
        from fvcore.nn import FlopCountAnalysis
    except Exception as e:  # noqa: BLE001
        return {'gmacs': None, 'reason': 'fvcore not available: %s: %s' % (type(e).__name__, e)}
    model.eval()
    x = torch.zeros(1, 3, size, size, device=device)
    with torch.no_grad():
        fca = FlopCountAnalysis(model, x)
        fca.unsupported_ops_warnings(False)
        fca.uncalled_modules_warnings(False)
        total = fca.total()
        unsupported = {k: int(v) for k, v in fca.unsupported_ops().items()}
    return {'gmacs': total / 1e9, 'unit': 'GMACs (fvcore counts one multiply-add as 1)',
            'ops_not_counted': unsupported}


def fps(model, size, device, warmup=20, iters=100):
    if device.type != 'cuda':
        return {'fps': None, 'reason': 'FPS is measured on GPU only'}
    model.eval()
    x = torch.randn(1, 3, size, size, device=device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
        for _ in range(warmup):
            model(x)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            model(x)
        torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
    return {'fps': iters / dt, 'ms_per_image': 1000.0 * dt / iters, 'warmup': warmup, 'iters': iters,
            'precision': 'fp16 (torch.autocast)', 'batch': 1,
            'peak_vram_gb': torch.cuda.max_memory_allocated(device) / 1024 ** 3}


def measure(model, device, sizes=(512, 1024), arch=None):
    out = {'arch': arch, 'device': str(device),
           'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None}
    out.update(count_params(model))
    out['gmacs'] = {}
    out['fps'] = {}
    for s in sizes:
        try:
            out['gmacs'][str(s)] = gmacs(model, s, device)
        except Exception as e:  # noqa: BLE001 - cost measurement must never stop a TRIAL
            out['gmacs'][str(s)] = {'gmacs': None, 'reason': '%s: %s' % (type(e).__name__, e)}
        try:
            out['fps'][str(s)] = fps(model, s, device)
        except Exception as e:  # noqa: BLE001
            out['fps'][str(s)] = {'fps': None, 'reason': '%s: %s' % (type(e).__name__, e)}
    big = str(max(sizes))
    out['peak_vram_inference_gb_at_%s' % big] = out['fps'][big].get('peak_vram_gb')
    return out


def summary(cost):
    g = {k: v.get('gmacs') for k, v in cost.get('gmacs', {}).items()}
    f = {k: v.get('fps') for k, v in cost.get('fps', {}).items()}
    return {'params_total': cost.get('params_total'), 'gmacs': g, 'fps_fp16': f}
