"""[new code] Helper of run_baseline.sh for the 4-run queue of one split (spec 7).

    python tools/queue_ctl.py status <out_root> <split_tag> <iters> <seed> [queue...]
        -> writes <out_root>/<split_tag>/queue_status_it<iters>_seed<seed>.json and prints a table
    python tools/queue_ctl.py early_stop <out_root> <split_tag> <iters> <seed> [--threshold 1.0]
        -> exit 0 = continue with O1/O2, exit 10 = stop (Δmax = O3 - B < threshold), exit 2 = B or O3 missing
"""
import argparse
import json
import os
import sys
import time


def run_dir(out_root, tag, oracle, iters, seed):
    return os.path.join(out_root, tag, 'mt_%s' % oracle, 'it%s' % iters, 'seed%s' % seed)


def state(d):
    if os.path.exists(os.path.join(d, 'final_eval.json')):
        with open(os.path.join(d, 'final_eval.json'), encoding='utf-8') as f:
            fe = json.load(f)
        return {'state': 'finished', 'miou_student': fe.get('miou_student'), 'miou_teacher': fe.get('miou_teacher')}
    if os.path.exists(os.path.join(d, 'STOPPED_spec9.json')):
        with open(os.path.join(d, 'STOPPED_spec9.json'), encoding='utf-8') as f:
            s9 = json.load(f)
        return {'state': 'STOPPED (spec 9)', 'iter': s9.get('iter'), 'message': (s9.get('message') or '')[:300]}
    st = {}
    if os.path.exists(os.path.join(d, 'run_status.json')):
        with open(os.path.join(d, 'run_status.json'), encoding='utf-8') as f:
            st = json.load(f)
    if os.path.exists(os.path.join(d, 'progress.json')):
        with open(os.path.join(d, 'progress.json'), encoding='utf-8') as f:
            p = json.load(f)
        return {'state': 'resumable', 'iter': p.get('iter'), 'last_status': st.get('code')}
    if st:
        return {'state': 'failed', 'last_status': st.get('code'), 'message': (st.get('message') or '')[:300]}
    return {'state': 'not started'}


def main():
    try:
        sys.stdout.reconfigure(encoding='utf-8')   # Δ on any console
    except (AttributeError, ValueError):
        pass
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['status', 'early_stop'])
    p.add_argument('out_root')
    p.add_argument('tag')
    p.add_argument('iters')
    p.add_argument('seed')
    p.add_argument('queue', nargs='*', default=['none', 'o3', 'o1', 'o2'])
    p.add_argument('--threshold', type=float, default=1.0)
    a = p.parse_args()

    if a.cmd == 'status':
        st = {o: state(run_dir(a.out_root, a.tag, o, a.iters, a.seed)) for o in a.queue}
        es = os.path.join(a.out_root, a.tag, 'early_stop_it%s_seed%s.json' % (a.iters, a.seed))
        out = {'split_tag': a.tag, 'iters': a.iters, 'seed': a.seed, 'queue': a.queue, 'runs': st,
               'early_stop': json.load(open(es, encoding='utf-8')) if os.path.exists(es) else None,
               'time': time.strftime('%Y-%m-%d %H:%M:%S')}
        os.makedirs(os.path.join(a.out_root, a.tag), exist_ok=True)
        path = os.path.join(a.out_root, a.tag, 'queue_status_it%s_seed%s.json' % (a.iters, a.seed))
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(out, f, indent=2)
        print('[queue] %s it%s seed%s:' % (a.tag, a.iters, a.seed))
        for o in a.queue:
            s = st[o]
            extra = ' mIoU S %.2f / T %.2f' % (s['miou_student'], s['miou_teacher']) if s['state'] == 'finished' \
                else (' iter %s' % s['iter'] if s['state'] == 'resumable' else '')
            print('[queue]   %-5s %s%s' % ('B' if o == 'none' else o.upper(), s['state'], extra))
        return 0

    b = state(run_dir(a.out_root, a.tag, 'none', a.iters, a.seed))
    o3 = state(run_dir(a.out_root, a.tag, 'o3', a.iters, a.seed))
    if b['state'] != 'finished' or o3['state'] != 'finished':
        print('[queue] early-stop check needs finished B and O3 runs')
        return 2
    dmax = o3['miou_student'] - b['miou_student']
    stop = dmax < a.threshold
    rec = {'delta_max': dmax, 'miou_student_B': b['miou_student'], 'miou_student_O3': o3['miou_student'],
           'threshold': a.threshold, 'decision': 'stop: O1/O2 not run' if stop else 'continue with O1/O2',
           'rule': 'spec 7.3: if Δmax = O3 - B (student mIoU, last iteration) < 1 point, stop and report to Huan',
           'time': time.strftime('%Y-%m-%d %H:%M:%S')}
    print('[queue] Δmax = O3 - B = %.2f - %.2f = %.2f -> %s' % (o3['miou_student'], b['miou_student'], dmax,
                                                               rec['decision']))
    if stop:
        with open(os.path.join(a.out_root, a.tag, 'early_stop_it%s_seed%s.json' % (a.iters, a.seed)), 'w',
                  encoding='utf-8') as f:
            json.dump(rec, f, indent=2)
        return 10
    return 0


if __name__ == '__main__':
    sys.exit(main())
