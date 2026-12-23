#!/bin/bash
# DAWF CPU test suite (spec section 7, step A): pytest over tests_dawf/, then a PASS/FAIL table T1-T13 + other groups
# (core smoke, data-leak, viz, vendor) and TEST_REPORT.md at the repo root.
#   bash tests_dawf/run_cpu_tests.sh [work_dir]          (default: test_work/tests_dawf, wiped first)
# Exit code = number of FAILING groups (a group with no test collected counts as failing).
# Works with Git-Bash (Windows) and bash on Kaggle (Linux). CPU only (CUDA_VISIBLE_DEVICES="").

cd "$(dirname "$0")/.." || exit 99
W=${1:-test_work/tests_dawf}
rm -rf "$W"; mkdir -p "$W"
PY=${PYTHON:-python}
export PYTHONIOENCODING=utf-8 CUDA_VISIBLE_DEVICES=""
CMD="$PY -m pytest -p no:cacheprovider -rA -v --junitxml=$W/junit.xml --basetemp=$W/tmp tests_dawf"
START=$(date +%s)
echo "== pytest tests_dawf (log: $W/pytest.log) =="
$CMD > "$W/pytest.log" 2>&1
PYTEST_RC=$?
END=$(date +%s)
tail -n 3 "$W/pytest.log"

$PY - "$W/junit.xml" "$W/pytest.log" "$PYTEST_RC" "$((END - START))" "$CMD" <<'PYEOF'
import os, platform, re, sys, time
import xml.etree.ElementTree as ET

junit, logp, rc, secs, cmd = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
CODES = [('T%d' % i, 'T%02d' % i) for i in range(1, 14)]
TITLES = {'T1': 'split by GT, drop 255', 'T2': 'pool 2 GPUs (+ gloo 2 proc), min_group', 'T3': 'EMA mu, var',
          'T4': 't* (example, real B, A~0, Delta<=0, clamp)', 'T5': 'start-up trajectory', 'T6': 'CutMix same box',
          'T7': 'weight_fn 3 rules, padding, boundary', 'T8': 'L_u / |Omega|, no grad at w=0',
          'T9': 'EMA teacher', 'T10': 'isolation (teacher, GT, diag/shadow)', 'T11': 'resume',
          'T12': 'regression vs B 7772bdbd', 'T13': 'diag zones, E1/E2'}
OTHER = [('core-smoke', 'test_core_smoke'), ('data-leak', 'test_data_leak'), ('viz', 'test_viz'),
         ('vendor', 'test_vendor_intact')]

cases = []
if os.path.exists(junit):
    for tc in ET.parse(junit).getroot().iter('testcase'):
        st, msg = 'passed', ''
        for tag in ('failure', 'error', 'skipped'):
            el = tc.find(tag)
            if el is not None:
                st = {'failure': 'failed', 'error': 'error', 'skipped': 'skipped'}[tag]
                msg = ((el.get('message') or '') + '\n' + (el.text or '')).strip()
                break
        cases.append({'cls': tc.get('classname') or '', 'name': tc.get('name') or '', 'status': st, 'msg': msg,
                      'time': float(tc.get('time') or 0)})


def group_of(c):
    m = re.search(r'test_T(\d\d)_', c['name']) or re.search(r'test_T(\d\d)_', c['cls'])
    if m:
        return 'T%d' % int(m.group(1))
    for g, mod in OTHER:
        if mod in c['cls']:
            return g
    return 'other'


groups = {}
for c in cases:
    groups.setdefault(group_of(c), []).append(c)
order = [k for k, _ in CODES] + [g for g, _ in OTHER] + (['other'] if 'other' in groups else [])
rows, n_fail_groups = [], 0
for g in order:
    cs = groups.get(g, [])
    np_ = sum(c['status'] == 'passed' for c in cs)
    nf = sum(c['status'] in ('failed', 'error') for c in cs)
    ns = sum(c['status'] == 'skipped' for c in cs)
    if not cs:
        verdict = 'FAIL (no test)'
    elif nf:
        verdict = 'FAIL'
    elif ns:
        verdict = 'PASS (%d SKIP)' % ns
    else:
        verdict = 'PASS'
    if verdict.startswith('FAIL'):
        n_fail_groups += 1
    rows.append((g, TITLES.get(g, ''), verdict, np_, nf, ns, sum(c['time'] for c in cs)))

line = '%-11s %-42s %-14s %5s %5s %5s %8s' % ('group', 'what', 'result', 'pass', 'fail', 'skip', 'time_s')
print('=' * len(line)); print(line); print('-' * len(line))
for r in rows:
    print('%-11s %-42s %-14s %5d %5d %5d %8.1f' % r)
print('=' * len(line))
for c in cases:
    if c['status'] == 'skipped':
        print('SKIP  %s::%s  %s' % (c['cls'], c['name'], c['msg'].splitlines()[0] if c['msg'] else ''))
fails = [c for c in cases if c['status'] in ('failed', 'error')]
for c in fails:
    print('FAIL  %s::%s' % (c['cls'], c['name']))
print('failing groups: %d | tests: %d passed, %d failed, %d skipped | pytest rc %d | %d s' % (
    n_fail_groups, sum(c['status'] == 'passed' for c in cases), len(fails),
    sum(c['status'] == 'skipped' for c in cases), rc, secs))
if not cases:
    print('no junit result: pytest could not run (see %s)' % logp)


def ver(mod):
    try:
        m = __import__(mod)
        return getattr(m, '__version__', '?')
    except Exception as e:  # noqa: BLE001
        return 'n/a (%s)' % type(e).__name__


md = ['# TEST_REPORT (DAWF CPU tests, spec 7 step A)', '',
      '- date: %s' % time.strftime('%Y-%m-%d %H:%M:%S'),
      '- command: `bash tests_dawf/run_cpu_tests.sh` -> `%s`' % cmd,
      '- runtime: %d s (pytest rc %d)' % (secs, rc),
      '- env: python %s | torch %s | numpy %s | pytest %s | %s' % (
          platform.python_version(), ver('torch'), ver('numpy'), ver('pytest'), platform.platform()),
      '- tolerances: 1e-6 default, real t* (T4) 1e-9, T5 1e-3 (answers parsed from the JSON block of '
      'notes/MT_R101_DAWF_train-vi-du-nho.md)', '',
      '| group | what | result | pass | fail | skip | time s |', '|---|---|---|---|---|---|---|']
for r in rows:
    md.append('| %s | %s | %s | %d | %d | %d | %.1f |' % r)
md += ['', '**Failing groups: %d**' % n_fail_groups, '']
sk = [c for c in cases if c['status'] == 'skipped']
if sk:
    md += ['## Skipped', ''] + ['- `%s::%s`: %s' % (c['cls'], c['name'], (c['msg'].splitlines() or [''])[0])
                               for c in sk] + ['']
if fails:
    md += ['## Failures', '']
    for c in fails:
        ex = c['msg'][-2500:]
        md += ['### `%s::%s`' % (c['cls'], c['name']), '', '```', ex, '```', '']
elif not cases:
    md += ['## pytest did not produce results', '', '```', open(logp, encoding='utf-8', errors='replace').read()[-3000:],
           '```', '']
with open('TEST_REPORT.md', 'w', encoding='utf-8', newline='\n') as f:
    f.write('\n'.join(md) + '\n')
print('TEST_REPORT.md written')
sys.exit(min(n_fail_groups, 255))
PYEOF
