"""[new code] Minimal torch.distributed helpers (launch with torchrun; a single process when WORLD_SIZE is unset)."""
import datetime
import os

import torch
import torch.distributed as dist


class DistInfo(object):
    def __init__(self, rank=0, local_rank=0, world_size=1, device=torch.device('cpu'), ddp=False, backend=None):
        self.rank, self.local_rank, self.world_size = rank, local_rank, world_size
        self.device, self.ddp, self.backend = device, ddp, backend

    @property
    def main(self):
        return self.rank == 0


def init_dist(device_type='cuda', timeout_hours=2.0):
    world = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    local = int(os.environ.get('LOCAL_RANK', '0'))
    if device_type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('DEVICE=cuda but no GPU is visible')
        torch.cuda.set_device(local)
        device = torch.device('cuda', local)
    else:
        device = torch.device('cpu')
    if world > 1:
        backend = 'nccl' if device.type == 'cuda' else 'gloo'
        dist.init_process_group(backend=backend, timeout=datetime.timedelta(hours=timeout_hours))
        return DistInfo(rank, local, world, device, True, backend)
    return DistInfo(0, 0, 1, device, False, None)


def barrier(di):
    if di.ddp:
        dist.barrier()


def all_reduce_sum(t, di):
    if di.ddp:
        t = t.clone()
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t


def any_flag(flag, di):
    """True on every rank if any rank says True."""
    if not di.ddp:
        return bool(flag)
    t = torch.tensor([1.0 if flag else 0.0], device=di.device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return bool(t.item() > 0)


def broadcast_object(obj, di, src=0):
    if not di.ddp:
        return obj
    lst = [obj]
    dist.broadcast_object_list(lst, src=src)
    return lst[0]


def all_gather_object(obj, di):
    if not di.ddp:
        return [obj]
    out = [None] * di.world_size
    dist.all_gather_object(out, obj)
    return out


def unwrap(model):
    return model.module if hasattr(model, 'module') else model


def cleanup(di):
    if di.ddp and dist.is_initialized():
        dist.destroy_process_group()
