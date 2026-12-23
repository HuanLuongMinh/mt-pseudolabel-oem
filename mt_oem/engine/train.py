"""[new code] Mean-teacher training of one run (B or an oracle), iteration based (spec 2, 3, 5, 6).

Launched by tools/run.sh (torchrun for 2 GPUs, plain python on CPU). The result code of the run is written by rank 0
to <save_path>/run_status.json (0 finished / trial done, 3 stopped for resume, 4 stop rule, 2 config, 1 error)
because torchrun turns any non-zero worker exit into a generic failure.
"""
import argparse
import os
import random
import signal
import sys
import time
import traceback

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from mt_oem.cost.model_cost import measure, summary
from mt_oem.data.oem_dataset import EpochSampler, OEMDataset, UNLABELED_GT_READS
from mt_oem.engine.dist import (all_gather_object, any_flag, barrier, broadcast_object, cleanup, init_dist,
                                unwrap)
from mt_oem.engine.ema import ema_update, make_teacher
from mt_oem.engine.losses import mt_losses
from mt_oem.engine.run_context import (ConfigError, RunContext, StopRun, get_logger, pick_vis_ids, read_json,
                                       write_json, write_status)
from mt_oem.models import build_model, param_groups
from mt_oem.models.resnet import PretrainedMismatch
from mt_oem.weighting import get_weight_fn


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('1', 'true', 'yes', 'y'):
        return True
    if v.lower() in ('0', 'false', 'no', 'n'):
        return False
    raise argparse.ArgumentTypeError('boolean expected, got %r' % v)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description='mean-teacher DeepLabV3+ on OEM (B / oracles)')
    # data / run
    p.add_argument('--config', default='configs/oem.yaml')
    p.add_argument('--data_root', required=True)
    p.add_argument('--labeled_list', required=True)
    p.add_argument('--unlabeled_list', required=True)
    p.add_argument('--val_list', required=True)
    p.add_argument('--split_info', required=True)
    p.add_argument('--cities_json', required=True)
    p.add_argument('--save_path', required=True)
    p.add_argument('--split', required=True)
    p.add_argument('--split_seed', type=int, default=0)
    p.add_argument('--oracle', default='none')
    # schedule
    p.add_argument('--iters', type=int, default=20000)
    p.add_argument('--eval_every', type=int, default=2000)
    p.add_argument('--ckpt_every', type=int, default=500)
    p.add_argument('--trial_iters', type=int, default=0)
    p.add_argument('--log_every', type=int, default=50)
    # method (spec 3; identical for every run)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--tau', type=float, default=0.95)
    p.add_argument('--ema', type=float, default=0.99)
    p.add_argument('--lambda_u', type=float, default=1.0)
    p.add_argument('--base_lr', type=float, default=0.001)
    p.add_argument('--lr_backbone', type=float, default=1.0)
    p.add_argument('--lr_head', type=float, default=10.0)
    p.add_argument('--momentum', type=float, default=0.9)
    p.add_argument('--weight_decay', type=float, default=1e-4)
    p.add_argument('--poly_power', type=float, default=0.9)
    p.add_argument('--batch_size', type=int, default=2, help='per GPU, per loader')
    p.add_argument('--crop_size', type=int, default=512)
    p.add_argument('--cutmix_p', type=float, default=1.0)
    p.add_argument('--arch', default='deeplabv3plus_r101')
    p.add_argument('--pretrained', default='')
    # system
    p.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    p.add_argument('--amp', type=str2bool, default=True)
    p.add_argument('--num_workers', type=int, default=2)
    p.add_argument('--max_session_hours', type=float, default=11.0)
    p.add_argument('--safety_min', type=float, default=20.0)
    p.add_argument('--session_start', type=float, default=0.0)
    p.add_argument('--min_free_gb', type=float, default=3.0)
    p.add_argument('--output_root', default='', help='folder saved as Kaggle output (size limit), e.g. /kaggle/working')
    p.add_argument('--max_output_gb', type=float, default=18.0, help='Kaggle keeps <= 20 GB of /kaggle/working')
    p.add_argument('--collapse_frac', type=float, default=0.9)
    p.add_argument('--vis_num', type=int, default=4)
    p.add_argument('--vis_seed', type=int, default=0)
    p.add_argument('--cost_sizes', default='512,1024')
    p.add_argument('--stop_after_iters', type=int, default=0, help='tests: behave as if the session ended here')
    return p.parse_args(argv)


def make_loader(ds, sampler, bs, workers, pin, seed):
    g = torch.Generator()
    g.manual_seed(seed)   # own generator: building a loader never consumes the global torch RNG
    return DataLoader(ds, batch_size=bs, sampler=sampler, num_workers=workers, pin_memory=pin, drop_last=True,
                      generator=g)


def run(args, di, logger):
    a = args
    cfg = yaml.safe_load(open(a.config, encoding='utf-8'))
    random.seed(a.seed + di.rank)
    np.random.seed(a.seed + di.rank)
    torch.manual_seed(a.seed + di.rank)
    torch.backends.cudnn.benchmark = di.device.type == 'cuda'
    amp = bool(a.amp and di.device.type == 'cuda')
    a.amp = amp

    weight_fn = get_weight_fn(a.oracle)
    need_gt = weight_fn.needs_gt
    cities = read_json(a.cities_json)
    split_info = read_json(a.split_info, {})
    seen = cities['seen']

    strong = {'jitter': (0.5, 0.5, 0.5, 0.25), 'p_jitter': 0.8, 'p_gray': 0.2, 'p_blur': 0.5}
    ds_u = OEMDataset(a.data_root, 'train_u', a.unlabeled_list, a.crop_size, need_gt=need_gt, seed=a.seed,
                      cutmix_p=a.cutmix_p, strong=strong)
    ds_l = OEMDataset(a.data_root, 'train_l', a.labeled_list, a.crop_size, nsample=len(ds_u), seed=a.seed)
    ds_v = OEMDataset(a.data_root, 'val', a.val_list)
    n_labeled = len(OEMDataset(a.data_root, 'train_l', a.labeled_list, a.crop_size).items)
    samp_u = EpochSampler(len(ds_u), a.batch_size, di.world_size, di.rank, seed=a.seed * 1000 + 1)
    samp_l = EpochSampler(len(ds_l), a.batch_size, di.world_size, di.rank, seed=a.seed * 1000 + 2)
    ipe = samp_u.batches_per_epoch
    if ipe < 1:
        raise ConfigError('fewer unlabeled images (%d) than one batch on every GPU (%d x %d)' % (
            len(ds_u), a.batch_size, di.world_size))
    ramp = ipe                                   # lambda_u ramp-up over 1 epoch (spec 3)

    student = build_model(a.arch, nclass=cfg['nclass'], pretrained=a.pretrained or None,
                          replace_stride_with_dilation=cfg['replace_stride_with_dilation'],
                          dilations=cfg['dilations'])
    rep = getattr(student.backbone, 'pretrained_report', None)
    if rep:
        logger.info('[pretrained] %s: %d/%d keys matched (%.1f%%), missing %d, unexpected %d, wrong shape %d' % (
            rep['path'], rep['n_matched'], rep['n_model_keys'], 100 * rep['match_ratio'], len(rep['missing']),
            len(rep['unexpected']), len(rep['wrong_shape'])))
    teacher = make_teacher(student).to(di.device)      # plain BatchNorm, eval, no grad
    student = student.to(di.device)
    if di.ddp:
        student = torch.nn.SyncBatchNorm.convert_sync_batchnorm(student)
        student = torch.nn.parallel.DistributedDataParallel(
            student, device_ids=[di.local_rank] if di.device.type == 'cuda' else None, broadcast_buffers=False)
    optimizer = torch.optim.SGD(param_groups(unwrap(student), a.base_lr, a.lr_backbone, a.lr_head), lr=a.base_lr,
                                momentum=a.momentum, weight_decay=a.weight_decay)
    scaler = torch.amp.GradScaler(di.device.type, enabled=amp)

    vis_ids = pick_vis_ids(ds_v.ids, seen, a.vis_num, a.vis_seed)
    info = {
        'n_train': split_info.get('n_train'), 'n_labeled': n_labeled, 'n_unlabeled': len(ds_u),
        'n_val': len(ds_v), 'n_val_seen': cities.get('n_val_seen'), 'n_val_unseen': cities.get('n_val_unseen'),
        'iters_per_epoch': ipe, 'ramp_iters': ramp, 'epochs_equiv': a.iters / ipe,
        'labeled_md5': split_info.get('labeled_md5'), 'unlabeled_md5': split_info.get('unlabeled_md5'),
        'val_md5': split_info.get('val_md5'), 'labeled_sha1': split_info.get('labeled_sha1'),
        'unlabeled_sha1': split_info.get('unlabeled_sha1'), 'data_root': a.data_root,
        'labeled_list': a.labeled_list, 'unlabeled_list': a.unlabeled_list, 'val_list': a.val_list,
        'cities_json': a.cities_json, 'seen_cities': seen, 'unseen_cities': cities['unseen'], 'vis_ids': vis_ids,
        'weight_fn_version': weight_fn.version, 'needs_gt': need_gt,
        'strong_aug': {'color_jitter': [0.5, 0.5, 0.5, 0.25], 'p_jitter': 0.8, 'p_gray': 0.2, 'p_blur': 0.5},
        'pretrained': a.pretrained or None,
        'pretrained_match': None if not rep else {k: rep[k] for k in ('n_matched', 'n_model_keys', 'match_ratio')},
        'ema_buffers': 'BatchNorm running stats EMA-ed with the same a_t (teacher always in eval)',
        'student_forward': 'one forward on cat(labeled weak, unlabeled strong+CutMix)',
    }
    ctx = RunContext(a, cfg, di, logger)
    it = ctx.start(student, teacher, optimizer, scaler, info)

    def on_signal(signum, frame):
        ctx.stop_signal = True
        logger.info('[signal] %d received: will save last.pth and stop at the next iteration' % signum)
    for s in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(s, on_signal)
        except (ValueError, OSError):
            pass

    trial = a.trial_iters > 0
    total = a.trial_iters if trial else a.iters
    pin = di.device.type == 'cuda'
    val_loader = DataLoader(ds_v, batch_size=1, shuffle=False, num_workers=min(a.num_workers, 2), pin_memory=pin)
    res = None
    t_session = time.time()
    train_peak = {'alloc': 0, 'reserved': 0}

    while it < total:
        epoch, start_b = divmod(it, ipe)
        samp_u.set_epoch(epoch, start_b)
        samp_l.set_epoch(epoch, start_b)
        dl_u = make_loader(ds_u, samp_u, a.batch_size, a.num_workers, pin, a.seed)
        dl_l = make_loader(ds_l, samp_l, a.batch_size, a.num_workers, pin, a.seed)
        for batch_l, batch_u in zip(dl_l, dl_u):
            next_is_eval = (it + 1) % a.eval_every == 0 or it + 1 == total
            stop = ctx.should_stop(it, next_is_eval)
            if a.stop_after_iters and it >= a.stop_after_iters and not trial:
                stop = True
            if stop and not trial:
                ctx.save_last(it, student, teacher, optimizer, scaler)
                left = a.iters - it
                msg = 'STOPPED FOR RESUME at iter %d (%d left, session %.2f h): run the SAME command in the next ' \
                      'session' % (it, left, (time.time() - t_session) / 3600.0)
                logger.info(msg)
                return 3, msg, it

            factor = (1.0 - it / a.iters) ** a.poly_power
            for g in optimizer.param_groups:
                g['lr'] = a.base_lr * g['lr_mult'] * factor
            lam = a.lambda_u * min(1.0, it / ramp)
            student.train()
            loss_sup, loss_u, aux = mt_losses(student, teacher, batch_l, batch_u, weight_fn, a.tau, amp, di.device)
            bad = not bool(torch.isfinite(loss_sup.detach()) and torch.isfinite(loss_u.detach()))
            if any_flag(bad, di):        # every rank stops together (no rank left waiting in backward)
                raise StopRun('non-finite loss at iter %d (rank %d: L_sup %s, L_u %s) - spec 9: stop and report' % (
                    it, di.rank, float(loss_sup), float(loss_u)))
            loss = loss_sup + lam * loss_u
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            # t = optimizer steps done INCLUDING this one (as global_step in the Mean Teacher reference code):
            # first update a_1 = 0.5, a_t reaches alpha = 0.99 at t = 99
            ema_a = ema_update(teacher, unwrap(student), it + 1, a.ema)
            it += 1
            ctx.after_iter(it, it / ipe, optimizer, loss_sup.item(), loss_u.item(), lam, ema_a, aux['sums'])

            if it % a.eval_every == 0 or it == total:
                if di.device.type == 'cuda':   # record the TRAIN peak before eval resets the counters on rank 0
                    train_peak['alloc'] = max(train_peak['alloc'], torch.cuda.max_memory_allocated(di.device))
                    train_peak['reserved'] = max(train_peak['reserved'], torch.cuda.max_memory_reserved(di.device))
                barrier(di)
                collapse_msg = None
                if di.main:
                    res = ctx.run_eval(unwrap(student), teacher, val_loader, it, seen, vis_ids)
                    if not trial:
                        ctx.save_teacher(it, teacher)
                    try:
                        ctx.check_collapse(res)
                    except StopRun as e:
                        collapse_msg = str(e)
                student.train()
                collapse_msg = broadcast_object(collapse_msg, di)
                if collapse_msg:
                    raise StopRun(collapse_msg)
                if it < total and not trial:
                    ctx.save_last(it, student, teacher, optimizer, scaler)
            elif it % a.ckpt_every == 0 and not trial:
                ctx.save_last(it, student, teacher, optimizer, scaler)
            if it >= total:
                break

    if res is None and di.main:      # resumed exactly at the end (eval not written yet)
        res = ctx.run_eval(unwrap(student), teacher, val_loader, it, seen, vis_ids)
        if not trial:
            ctx.save_teacher(it, teacher)
    barrier(di)
    if trial:
        mem = {}
        if di.device.type == 'cuda':
            mem = {'train_peak_allocated_gb': train_peak['alloc'] / 1024 ** 3,
                   'train_peak_reserved_gb': train_peak['reserved'] / 1024 ** 3,
                   'note': 'measured before the evaluation (eval peak: eval_peak_allocated_gb, rank 0)',
                   'gpu': torch.cuda.get_device_name(di.device)}
        mems = all_gather_object(mem, di)
        if di.main:
            sizes = tuple(int(s) for s in a.cost_sizes.split(','))
            cost = measure(unwrap(student), di.device, sizes=sizes, arch=a.arch)
            cost['note'] = 'student after %d TRIAL iterations, eval mode' % it
            write_json(os.path.join(a.save_path, 'model_cost.json'), cost)
            ctx.finish_trial(res, mems, summary(cost))
        barrier(di)
        return 0, 'trial done', it
    ctx.finish(it, student, teacher, res)
    return 0, 'finished', it


def main(argv=None):
    args = parse_args(argv)
    di = init_dist(args.device)
    os.makedirs(args.save_path, exist_ok=True)
    logger = get_logger(args.save_path, di.main)
    code, msg, it = 1, '', None
    try:
        code, msg, it = run(args, di, logger)
    except StopRun as e:
        code, msg = 4, 'STOP RULE (spec 9): %s' % e
    except torch.cuda.OutOfMemoryError as e:
        code, msg = 4, 'CUDA OOM in training with AMP + batch %d/GPU (spec 9: do not reduce crop/batch, ask Huan): ' \
                       '%s' % (args.batch_size, str(e).splitlines()[0])
    except (ConfigError, PretrainedMismatch) as e:
        code, msg = 2, str(e)
    except Exception as e:  # noqa: BLE001
        code, msg = 1, '%s: %s\n%s' % (type(e).__name__, e, traceback.format_exc())
    if code not in (0, 3):
        logger.warning('ERROR (code %d, rank %d): %s' % (code, di.rank, msg))
    if di.main:
        write_status(args.save_path, code, msg, it)
    elif code not in (0, 3):      # a failure on another rank must not be lost (tools/run.sh takes the worst code)
        write_status(args.save_path, code, msg, it, name='run_status_rank%d.json' % di.rank)
    if code == 4 and di.main:     # spec 9 stop rules are sticky: tools/run.sh refuses to resume without FORCE
        write_json(os.path.join(args.save_path, 'STOPPED_spec9.json'), {'code': code, 'message': msg, 'iter': it,
                                                                         'time': time.strftime('%Y-%m-%d %H:%M:%S')})
    if args.num_workers == 0:
        logger.info('unlabeled hidden-GT reads: %d (oracle %s)' % (UNLABELED_GT_READS['n'], args.oracle))
    cleanup(di)
    return code


if __name__ == '__main__':
    rc = main()
    sys.exit(0 if rc in (0, 3) else rc)
