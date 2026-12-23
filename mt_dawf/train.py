"""DAWF / fixed-threshold mean-teacher run on top of baseline B (spec train DAWF tau080; DESIGN sections 1, 4-6).

    python -m mt_dawf.train <all flags of mt_oem.engine.train> --weight_rule dawf|fixed [--tau_rule 0.80] ...

run() is a CONTROLLED COPY of mt_oem.engine.train.run (B, commit 7772bdbd): the same seeds, datasets, samplers,
loaders, model, optimizer, LR schedule, lambda_u ramp, EMA teacher, evaluation, checkpoints, session limit and exit
codes. B's run() cannot be reused because it hard-codes mt_losses(); every deviation from B is marked `# DAWF:`.
Result codes in run_status.json as B: 0 finished / trial done, 3 stopped for resume, 4 stop rule, 2 config, 1 error.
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
from mt_oem.engine.run_context import (ConfigError, StopRun, get_logger, pick_vis_ids, read_json,
                                       write_json, write_status)
from mt_oem.engine.train import make_loader, parse_args as b_parse_args, str2bool
from mt_oem.models import build_model, param_groups
from mt_oem.models.resnet import PretrainedMismatch

from mt_dawf.context import DawfRunContext                           # DAWF
from mt_dawf.losses import dawf_step                                 # DAWF
from mt_dawf.rules import make_rule                                  # DAWF
from mt_dawf.threshold import ThresholdState                         # DAWF


# DAWF: flags added on top of B's parser (B's parse_args is reused unchanged for every other flag)
def dawf_parser():
    p = argparse.ArgumentParser(description='DAWF / fixed-threshold flags (on top of mt_oem.engine.train)',
                                add_help=False, allow_abbrev=False)   # '--tau' must NOT match '--tau_rule'
    p.add_argument('--weight_rule', choices=['fixed', 'dawf'], default='dawf')
    p.add_argument('--tau_rule', type=float, default=0.95, help='TAU of the fixed rule (unused by dawf)')
    p.add_argument('--stats_m', type=float, default=0.99)
    p.add_argument('--min_group', type=int, default=10)
    p.add_argument('--shadow_stats', type=str2bool, default=True)
    p.add_argument('--diag_every', type=int, default=500, help='0 = off')
    p.add_argument('--diag_n', type=int, default=50)
    p.add_argument('--probe_list', default='')
    p.add_argument('--run_name', default='')
    p.add_argument('--design_list', default='', help='design.txt (probe = its head; leak check)')
    p.add_argument('--expect_counts', default='287/2016/384', help="labeled/unlabeled/val; '' = no check (fake data)")
    p.add_argument('--dense_log_every', type=int, default=10)
    p.add_argument('--dense_log_until', type=int, default=1000)
    return p


def parse_args(argv=None):
    """B's parse_args for B's flags (incl. --tau = host tau 0.95) + the DAWF flags."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if '-h' in argv or '--help' in argv:
        dawf_parser().print_help()
        print('\n--- flags of mt_oem.engine.train (B) ---')
    d, rest = dawf_parser().parse_known_args(argv)
    a = b_parse_args(rest)
    for k, v in vars(d).items():
        setattr(a, k, v)
    if not a.run_name:
        a.run_name = default_run_name(a.weight_rule, a.tau_rule)
    return a


def default_run_name(weight_rule, tau_rule):
    if weight_rule == 'dawf':
        return 'dawf'
    return 'tau%03d' % int(round(float(tau_rule) * 100))       # 0.80 -> tau080, 0.95 -> tau095


def fixed_name(weight_rule, tau_rule):
    """Run directory name of DESIGN 4 (fixed 0.95 -> fixed095)."""
    if weight_rule == 'dawf':
        return 'dawf'
    t = int(round(float(tau_rule) * 100))
    return 'fixed095' if t == 95 else 'tau%03d' % t


def make_probe(a, di):
    """DAWF: probe loader (rank 0 only). Uses mt_dawf.probe_data when present (DATA agent), else the same thing."""
    if a.diag_every <= 0 or not di.main:
        return None
    if not a.probe_list or not os.path.exists(a.probe_list):
        raise ConfigError('DIAG_EVERY=%d but the probe list %r does not exist (first %d images of design.txt)' % (
            a.diag_every, a.probe_list, a.diag_n))
    try:
        from mt_dawf.probe_data import make_probe_loader
        return make_probe_loader(a.data_root, a.probe_list)
    except ImportError:
        ds = OEMDataset(a.data_root, 'val', a.probe_list)
        g = torch.Generator()
        g.manual_seed(0)
        return DataLoader(ds, batch_size=1, shuffle=False, num_workers=0, generator=g)


def run(args, di, logger):
    a = args
    # DAWF: ORACLE must stay 'none' (spec 5); hidden GT never reaches training
    if a.oracle != 'none':
        raise ConfigError('ORACLE=%r: this spec requires ORACLE=none (WEIGHT_RULE=%s)' % (a.oracle, a.weight_rule))
    cfg = yaml.safe_load(open(a.config, encoding='utf-8'))
    random.seed(a.seed + di.rank)
    np.random.seed(a.seed + di.rank)
    torch.manual_seed(a.seed + di.rank)
    torch.backends.cudnn.benchmark = di.device.type == 'cuda'
    amp = bool(a.amp and di.device.type == 'cuda')
    a.amp = amp

    # DAWF: the weight_fn is a rule object reading a ThresholdState (B: get_weight_fn(a.oracle))
    state = ThresholdState(nclass=cfg['nclass'], m=a.stats_m, min_group=a.min_group)
    weight_fn = make_rule(a.weight_rule, a.tau_rule, state)
    stats_on = a.weight_rule == 'dawf' or bool(a.shadow_stats)
    need_gt = weight_fn.needs_gt
    assert not need_gt
    # DAWF: data-leak checks (lists disjoint, counts, probe = head of design.txt, never confirm.txt)
    from mt_dawf.leakcheck import LeakCheckError, assert_train_u_safe, run_leak_checks
    try:
        leak = run_leak_checks(a)
    except LeakCheckError as e:
        raise ConfigError('data-leak check failed (spec 10: stop and ask Huan): %s' % e)
    cities = read_json(a.cities_json)
    split_info = read_json(a.split_info, {})
    seen = cities['seen']

    strong = {'jitter': (0.5, 0.5, 0.5, 0.25), 'p_jitter': 0.8, 'p_gray': 0.2, 'p_blur': 0.5}
    ds_u = OEMDataset(a.data_root, 'train_u', a.unlabeled_list, a.crop_size, need_gt=False, seed=a.seed,
                      cutmix_p=a.cutmix_p, strong=strong)                 # DAWF: need_gt=False explicitly
    try:                                                                    # DAWF: structural leak check
        assert_train_u_safe(ds_u)
    except LeakCheckError as e:
        raise ConfigError('data-leak check failed: %s' % e)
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
        # DAWF
        'leak_checks': leak,
        'teacher_labeled_forward': 'extra teacher forward (eval, no_grad) on the same labeled weak crop for t* '
                                   'statistics (%s)' % ('on' if stats_on else 'off'),
    }
    ctx = DawfRunContext(a, cfg, di, logger, state, weight_fn, stats_on)     # DAWF (B: RunContext)
    it = ctx.start(student, teacher, optimizer, scaler, info)

    # DAWF: diagnostics probe (rank 0), rows after the checkpoint dropped on resume
    probe_loader = make_probe(a, di)
    diag_csv = os.path.join(a.save_path, 'diag_log.csv')
    if di.main and a.diag_every > 0:
        from mt_dawf.diag import truncate_diag
        if ctx.resumed:
            truncate_diag(diag_csv, cfg['class_names'], it)
        elif os.path.exists(diag_csv) and not ctx.trial:
            os.remove(diag_csv)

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

    def do_diag(it_now):    # DAWF: rank 0 runs, the other ranks wait at the barrier
        if a.diag_every <= 0:
            return
        barrier(di)
        if di.main:
            from mt_dawf.diag import run_diag
            try:
                run_diag(teacher, probe_loader, it_now, weight_fn.threshold(), state.t if stats_on else None,
                         di.device, amp, cfg['nclass'], cfg['class_names'], diag_csv,
                         mode=ctx.eval_mode_state or 'original', window=a.crop_size, logger=logger)
            except torch.cuda.OutOfMemoryError as e:
                logger.info('[diag] CUDA OOM, skipped at iter %d: %s' % (it_now, str(e).splitlines()[0]))
                torch.cuda.empty_cache()
            except Exception as e:  # noqa: BLE001 - diagnostics must never stop training
                msg = '[it %d] WARNING diag failed, skipped: %s: %s' % (it_now, type(e).__name__, e)
                logger.info(msg + '\n' + traceback.format_exc())
                try:
                    with open(ctx.warn_path, 'a', encoding='utf-8') as f:
                        f.write('%s %s\n' % (time.strftime('%Y-%m-%d %H:%M:%S'), msg))
                except OSError:
                    pass
        barrier(di)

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
            # DAWF: (1) labeled-crop teacher statistics -> t*, then B's mt_losses with the rule (B: mt_losses only)
            loss_sup, loss_u, aux, dinfo = dawf_step(student, teacher, batch_l, batch_u, weight_fn, state, a.tau,
                                                     amp, di.device, di, stats_on)
            bad = not bool(torch.isfinite(loss_sup.detach()) and torch.isfinite(loss_u.detach()))
            if stats_on and not np.isfinite(state.t):    # DAWF: t* must stay finite
                bad = True
            if any_flag(bad, di):        # every rank stops together (no rank left waiting in backward)
                raise StopRun('non-finite loss at iter %d (rank %d: L_sup %s, L_u %s, t* %s) - spec 10: stop and '
                              'report' % (it, di.rank, float(loss_sup), float(loss_u), state.t))
            loss = loss_sup + lam * loss_u
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            # t = optimizer steps done INCLUDING this one (as global_step in the Mean Teacher reference code):
            # first update a_1 = 0.5, a_t reaches alpha = 0.99 at t = 99
            ema_a = ema_update(teacher, unwrap(student), it + 1, a.ema)
            it += 1
            ctx.after_iter(it, it / ipe, optimizer, loss_sup.item(), loss_u.item(), lam, ema_a, aux['sums'],
                           dinfo)                                                          # DAWF: + dinfo

            # DAWF: diagnostics every DIAG_EVERY iterations and at the last one (before the eval of that iteration)
            if a.diag_every > 0 and (it % a.diag_every == 0 or it == total):
                do_diag(it)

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
        code, msg = 4, 'STOP RULE (spec 10): %s' % e
    except torch.cuda.OutOfMemoryError as e:
        code, msg = 4, 'CUDA OOM in training with AMP + batch %d/GPU (spec 8: do not reduce crop/batch, ask Huan): ' \
                       '%s' % (args.batch_size, str(e).splitlines()[0])
    except (ConfigError, PretrainedMismatch) as e:
        code, msg = 2, str(e)
    except Exception as e:  # noqa: BLE001
        code, msg = 1, '%s: %s\n%s' % (type(e).__name__, e, traceback.format_exc())
    if code not in (0, 3):
        logger.warning('ERROR (code %d, rank %d): %s' % (code, di.rank, msg))
    if di.main:
        write_status(args.save_path, code, msg, it)
    elif code not in (0, 3):      # a failure on another rank must not be lost (run_one.sh takes the worst code)
        write_status(args.save_path, code, msg, it, name='run_status_rank%d.json' % di.rank)
    if code == 4 and di.main:     # stop rules are sticky: run_one.sh refuses to resume without FORCE
        write_json(os.path.join(args.save_path, 'STOPPED_spec9.json'), {'code': code, 'message': msg, 'iter': it,
                                                                         'time': time.strftime('%Y-%m-%d %H:%M:%S')})
    if args.num_workers == 0:
        logger.info('unlabeled hidden-GT reads: %d (oracle %s)' % (UNLABELED_GT_READS['n'], args.oracle))
    cleanup(di)
    return code


if __name__ == '__main__':
    rc = main()
    sys.exit(0 if rc in (0, 3) else rc)
