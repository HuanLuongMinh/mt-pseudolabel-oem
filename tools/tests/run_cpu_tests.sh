#!/bin/bash
# CPU test suite (spec 8 + plan): unit tests (pytest) then end-to-end runs of run_baseline.sh on fake data.
#   bash tools/tests/run_cpu_tests.sh [work_dir]          (default: test_work/cpu_tests, wiped first)
# Prints PASS/FAIL per check; exit code = number of failures.
# Origin: structure of Huan's own tools/tests/run_cpu_tests.sh in CCVC_Demo (b44dc57); checks rewritten.

cd "$(dirname "$0")/../.." || exit 99
W=${1:-test_work/cpu_tests}
rm -rf "$W"; mkdir -p "$W"
PY=${PYTHON:-python}
export PYTHONIOENCODING=utf-8
FAIL=0; NPASS=0
pass() { echo "PASS  $*"; NPASS=$((NPASS + 1)); }
fail() { echo "FAIL  $*"; FAIL=$((FAIL + 1)); }
check() { local msg=$1; shift; if "$@" >/dev/null 2>&1; then pass "$msg"; else fail "$msg"; fi; }
jget() { $PY -c "import json,sys; d=json.load(open(sys.argv[1])); print(eval(sys.argv[2], {}, {'d': d}))" "$1" "$2"; }

echo "== 0. unit tests (pytest): spec 8 items 1-7, 9-12 =="
if $PY -m pytest -q -p no:cacheprovider tools/tests > "$W/pytest.log" 2>&1; then
    pass "pytest: $(tail -n 1 "$W/pytest.log")"
else
    fail "pytest: $(tail -n 1 "$W/pytest.log") (see $W/pytest.log)"
fi
FV="$W/fvcore_pkgs"
if $PY -m pip install -q --target "$FV" fvcore > "$W/fvcore_install.log" 2>&1; then
    PYTHONPATH="$FV" $PY -m pytest -q -p no:cacheprovider tools/tests/test_model.py -k with_fvcore > "$W/pytest_fvcore.log" 2>&1 \
        && grep -q "1 passed" "$W/pytest_fvcore.log" && pass "8.9 GMACs with fvcore (installed in $FV only)" \
        || fail "8.9 GMACs with fvcore (see $W/pytest_fvcore.log)"
else
    echo "SKIP  8.9 GMACs with fvcore: pip could not install fvcore (offline?) - null path tested by pytest"
fi

echo "== 1. fake data (small tiles for the training runs) =="
$PY tools/tests/make_fake_oem.py --out "$W/input" --size 128 > /dev/null || { fail "fake data"; exit 1; }
export DEVICE=cpu SEARCH_ROOT="$W/input" RESTORE_DIR=none EXPECT_COUNTS="" CROP_SIZE=64 NUM_WORKERS=0
export COLLAPSE_FRAC=1.01 COST_SIZES=64 CKPT_EVERY_ITERS=2 LOG_EVERY=2
setroot() { export OUT_ROOT="$W/$1/exp/oem_mt" PART_ROOT="$W/$1/partitions/oem"; }
RB="bash run_baseline.sh"

echo "== 2. command line =="
setroot cli
$RB > "$W/cli0.log" 2>&1; [[ $? -eq 2 ]] && pass "no split -> error" || fail "no split -> error"
$RB 1/8 1/4 > "$W/cli1.log" 2>&1; [[ $? -eq 2 ]] && grep -q "only ONE split" "$W/cli1.log" && pass "two splits -> error" || fail "two splits -> error"
$RB "1/4 1/8" > "$W/cli2.log" 2>&1; [[ $? -eq 2 ]] && pass "'1/4 1/8' -> error" || fail "'1/4 1/8' -> error"
$RB 1/8 --force > "$W/cli3.log" 2>&1; [[ $? -eq 2 ]] && grep -q "needs --oracle" "$W/cli3.log" && pass "--force without --oracle -> error" || fail "--force without --oracle"
$RB 1/8 --dryrun --iters 6 > "$W/dry.log" 2>&1; RC=$?
[[ $RC -eq 0 ]] && grep -q "dry run: nothing trained" "$W/dry.log" && [[ ! -d "$OUT_ROOT/1_8_s0/mt_none" ]] \
    && pass "--dryrun: plan printed, nothing trained" || fail "--dryrun (rc $RC)"
grep -q "seen" "$W/dry.log" && grep -q "md5 labeled.txt" "$W/dry.log" && pass "split md5 + city table printed" || fail "md5/city table"

echo "== 3. split 1/8 and 1/4: separate directories, nested =="
$RB 1/4 --dryrun > "$W/dry14.log" 2>&1
L8="$PART_ROOT/1_8_s0/labeled.txt"; L4="$PART_ROOT/1_4_s0/labeled.txt"
check "1/8 labeled c 1/4 labeled" $PY -c "import sys; a=set(open(sys.argv[1]).read().split('\n'))-{''}; b=set(open(sys.argv[2]).read().split('\n'))-{''}; sys.exit(0 if a<b else 1)" "$L8" "$L4"
check "cities_1_8.json written" test -f "$PART_ROOT/1_8_s0/cities_1_8.json"

echo "== 4. TRIAL (spec 8.8): trial_report.json + model_cost.json =="
setroot trial
$RB 1/8 --trial --trial_iters 5 --iters 20 --eval_every 10 > "$W/trial.log" 2>&1; RC=$?
TD="$OUT_ROOT/1_8_s0/mt_none/it20/seed0/trial"
[[ $RC -eq 0 ]] && pass "TRIAL exit 0" || fail "TRIAL exit $RC"
for k in n_labeled n_unlabeled n_val labeled_md5 unlabeled_md5 val_md5 cities s_per_iter_median memory_per_gpu eval_time_s projection; do
    check "trial_report.$k" $PY -c "import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if sys.argv[2] in d else 1)" "$TD/trial_report.json" "$k"
done
check "trial projection formula: total_hours = ITERS*s/iter + n_evals*eval" $PY -c "
import json,sys; d=json.load(open(sys.argv[1])); p=d['projection']
exp=(p['iters']*d['s_per_iter_median']+p['n_evals']*d['eval_time_s'])/3600
sys.exit(0 if abs(p['total_hours']-exp)<1e-9 and p['n_evals']==2 else 1)" "$TD/trial_report.json"
for k in params_total params_trainable gmacs fps; do
    check "model_cost.$k" $PY -c "import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if sys.argv[2] in d else 1)" "$TD/model_cost.json" "$k"
done
check "TRIAL leaves no checkpoint" bash -c "! ls '$TD'/*.pth >/dev/null 2>&1"
check "TRIAL figures (eval + conf4 panels)" bash -c "ls '$TD'/vis/eval_it000005.png '$TD'/vis/conf4_it000005.png"
check "tools/model_cost.py standalone --arch" $PY tools/model_cost.py --arch deeplabv3plus_r50 --device cpu --sizes 64 --out "$W/cost_r50.json"

echo "== 5. queue of 4 runs with early stop (spec 7) =="
setroot queue
$RB 1/8 --iters 6 --eval_every 3 > "$W/queue.log" 2>&1; RC=$?
Q="$OUT_ROOT/1_8_s0"
[[ $RC -eq 0 ]] && pass "queue exit 0" || fail "queue exit $RC"
check "B and O3 finished" bash -c "test -f '$Q/mt_none/it6/seed0/final_eval.json' && test -f '$Q/mt_o3/it6/seed0/final_eval.json'"
DMAX=$($PY -c "import json; a=json.load(open('$Q/mt_o3/it6/seed0/final_eval.json'))['miou_student']; b=json.load(open('$Q/mt_none/it6/seed0/final_eval.json'))['miou_student']; print(a-b)")
if $PY -c "import sys; sys.exit(0 if float(sys.argv[1]) < 1 else 1)" "$DMAX"; then
    check "Δmax=$DMAX < 1 -> early stop file, O1/O2 not run" bash -c "test -f '$Q/early_stop_it6_seed0.json' && test ! -d '$Q/mt_o1' && test ! -d '$Q/mt_o2'"
else
    check "Δmax=$DMAX >= 1 -> O1/O2 run" bash -c "test -f '$Q/mt_o1/it6/seed0/final_eval.json' && test -f '$Q/mt_o2/it6/seed0/final_eval.json'"
fi
$RB 1/8 --iters 6 --eval_every 3 --no_early_stop > "$W/queue2.log" 2>&1; RC=$?
[[ $RC -eq 0 ]] && grep -q "run đã xong, bỏ qua" "$W/queue2.log" && pass "second call skips finished runs" || fail "second call (rc $RC)"
check "--no_early_stop runs O1 and O2" bash -c "test -f '$Q/mt_o1/it6/seed0/final_eval.json' && test -f '$Q/mt_o2/it6/seed0/final_eval.json'"
check "queue_status json" test -f "$Q/queue_status_it6_seed0.json"
check "results_summary.csv has 4 rows" $PY -c "import csv,sys; sys.exit(0 if len(list(csv.DictReader(open(sys.argv[1]))))==4 else 1)" "$OUT_ROOT/summary/results_summary.csv"
check "headroom.json Δ1/Δ2/Δmax (overall/seen/unseen)" $PY -c "
import json,sys; h=json.load(open(sys.argv[1]))[0]
sys.exit(0 if all(k in h and set(h[k])=={'overall','seen','unseen'} for k in ('delta1','delta2','delta_max')) else 1)" "$OUT_ROOT/summary/headroom.json"
check "compare + headroom figures" bash -c "ls '$OUT_ROOT'/summary/compare_1_8_s0_it6_seed0.png '$OUT_ROOT'/summary/headroom_1_8_s0_it6_seed0.png"
R="$Q/mt_none/it6/seed0"
for f in vis/eval_it000003.png vis/eval_it000006.png vis/conf4_it000006.png plots/miou_curve.png plots/seen_unseen_curve.png \
         plots/per_class_iou.png plots/loss_curve.png plots/pseudo_stats.png plots/conf4_curve.png teacher_3.pth teacher_6.pth \
         final.pth final_eval.json code_snapshot.zip config.json; do
    check "B output $f" test -f "$R/$f"
done
check "no last.pth after finish" test ! -f "$R/last.pth"
check "train_log fields (spec 5)" $PY -c "
import csv,sys; h=next(csv.reader(open(sys.argv[1])))
need={'iter','epoch','lr_backbone','lr_head','L_sup','L_u','lambda_u','s_per_iter','frac_conf','w_mean','kish','frac_conf_wrong','frac_unconf_right'}
sys.exit(0 if need<=set(h) else 1)" "$R/train_log.csv"
check "oracle-only columns empty for B, filled for O3" $PY -c "
import csv,sys; b=list(csv.DictReader(open(sys.argv[1]))); o=list(csv.DictReader(open(sys.argv[2])))
sys.exit(0 if all(r['frac_conf_wrong']=='' for r in b) and all(r['frac_conf_wrong']!='' for r in o) else 1)" "$R/train_log.csv" "$Q/mt_o3/it6/seed0/train_log.csv"
check "eval_log fields S/T + seen/unseen + IoU 8 classes" $PY -c "
import csv,sys; h=next(csv.reader(open(sys.argv[1])))
need={'miou_student','miou_teacher','miou_student_seen','miou_student_unseen','miou_teacher_seen','miou_teacher_unseen','n_val_seen','n_val_unseen'}
sys.exit(0 if need<=set(h) and sum(c.startswith('iou_S_') for c in h)==8 and sum(c.startswith('iou_T_') for c in h)==8 else 1)" "$R/eval_log.csv"
check "final_eval main number = student at last iteration" $PY -c "
import csv,json,sys; f=json.load(open(sys.argv[1])); rows=list(csv.DictReader(open(sys.argv[2])))
sys.exit(0 if f['iteration']==6 and abs(f['miou_student']-float(rows[-1]['miou_student']))<1e-3 else 1)" "$R/final_eval.json" "$R/eval_log.csv"
check "B never read unlabeled GT (config needs_gt false)" $PY -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))['needs_gt'] is False else 1)" "$R/config.json"
$PY tools/reproduce.py "$R" > "$W/repro.log" 2>&1
grep -q "bash run_baseline.sh 1/8 --oracle none --seed 0 --iters 6 --eval_every 3" "$W/repro.log" && grep -q "sha256 OK" "$W/repro.log" \
    && pass "reproduce.py prints the command + snapshot OK" || fail "reproduce.py"

echo "== 5b. per-image results + offline regrouping (no retraining) =="
check "per_image/eval_it000006.npz written" test -f "$R/per_image/eval_it000006.npz"
$PY tools/group_miou.py --npz "$R/per_image/eval_it000006.npz" --run_dir "$R" --by seen > "$W/grp_seen.log" 2>&1
check "group_miou --by seen == eval_log (student all/seen/unseen, |d| < 1e-3)" $PY -c "
import csv,json,sys
g=json.load(open(sys.argv[1]))['result']; r=list(csv.DictReader(open(sys.argv[2])))[-1]
pairs=[(g['all']['miou'], r['miou_student'])]
for k in ('seen','unseen'):
    if k in g: pairs.append((g[k]['miou'], r['miou_student_'+k]))
sys.exit(0 if all(abs(a-float(b))<1e-3 for a,b in pairs) else 1)" "$R/per_image/eval_it000006_by_seen_cm_S.json" "$R/eval_log.csv"
$PY tools/group_miou.py --npz "$R/per_image/eval_it000006.npz" --run_dir "$R" --key cm_T --by labeled_bins > "$W/grp_bins.log" 2>&1
check "group_miou --by labeled_bins (teacher) runs, groups cover all val images" $PY -c "
import json,sys; d=json.load(open(sys.argv[1]))['result']
sys.exit(0 if sum(v['n_images'] for k,v in d.items() if k!='all')==d['all']['n_images'] else 1)" "$R/per_image/eval_it000006_by_labeled_bins_cm_T.json"
$PY tools/eval_offline.py --run_dir "$R" --ckpt "$R/final.pth" --device cpu --out "$W/final_off.npz" > "$W/offline.log" 2>&1
check "eval_offline(final.pth) reproduces final_eval miou_student" $PY -c "
import json,sys,numpy as np; sys.path.insert(0,'.')
from mt_oem.engine.metrics import miou
m=miou(np.load(sys.argv[1])['cm'].sum(0)); f=json.load(open(sys.argv[2]))['miou_student']
print(m,f); sys.exit(0 if abs(m-f)<1e-3 else 1)" "$W/final_off.npz" "$R/final_eval.json"
$PY tools/eval_offline.py --run_dir "$R" --ckpt "$R/teacher_6.pth" --device cpu --out "$W/teach_off.npz" > "$W/offline_t.log" 2>&1
check "eval_offline(teacher_6.pth) reproduces final_eval miou_teacher" $PY -c "
import json,sys,numpy as np; sys.path.insert(0,'.')
from mt_oem.engine.metrics import miou
m=miou(np.load(sys.argv[1])['cm'].sum(0)); f=json.load(open(sys.argv[2]))['miou_teacher']
sys.exit(0 if abs(m-f)<1e-3 else 1)" "$W/teach_off.npz" "$R/final_eval.json"

echo "== 6. FORCE (spec 6) and sticky stop rules (spec 9) =="
$RB 1/8 --iters 6 --eval_every 3 --oracle none --force > "$W/force.log" 2>&1; RC=$?
[[ $RC -eq 0 ]] && ls -d "$Q"/mt_none/it6/seed0_old_* >/dev/null 2>&1 && test -f "$R/final_eval.json" \
    && pass "--force: finished run renamed (not deleted) and run again" || fail "--force (rc $RC)"
echo '{"code": 4, "message": "simulated collapse", "iter": 3}' > "$Q/mt_o3/it6/seed0/STOPPED_spec9.json"
rm -f "$Q/mt_o3/it6/seed0/final_eval.json"
$RB 1/8 --iters 6 --eval_every 3 --oracle o3 > "$W/sticky.log" 2>&1; RC=$?
[[ $RC -eq 4 ]] && grep -q "DỪNG theo quy tắc spec 9" "$W/sticky.log" && pass "spec-9 stop is sticky (exit 4, no resume)" || fail "sticky stop (rc $RC)"
$PY tools/queue_ctl.py status "$OUT_ROOT" 1_8_s0 6 0 o3 | grep -q "STOPPED (spec 9)" && pass "queue_ctl shows STOPPED" || fail "queue_ctl STOPPED"

echo "== 7. resume (spec 8.8): interrupted + resumed == uninterrupted =="
setroot cont
$RB 1/8 --iters 8 --eval_every 4 --oracle o2 > "$W/cont.log" 2>&1 || fail "continuous run"
CONT="$OUT_ROOT/1_8_s0/mt_o2/it8/seed0"
setroot resum
STOP_AFTER_ITERS=5 $RB 1/8 --iters 8 --eval_every 4 --oracle o2 > "$W/res1.log" 2>&1; RC=$?
RES="$OUT_ROOT/1_8_s0/mt_o2/it8/seed0"
[[ $RC -eq 3 ]] && test -f "$RES/last.pth" && [[ "$(jget "$RES/progress.json" "d['iter']")" == 5 ]] \
    && pass "interrupted at iter 5: exit 3 + last.pth" || fail "interruption (rc $RC)"
$RB 1/8 --iters 8 --eval_every 4 --oracle o2 > "$W/res2.log" 2>&1; RC=$?
[[ $RC -eq 0 ]] && grep -q "RESUME at iteration 5" "$RES/log.txt" && pass "resumed at iteration 5 and finished" || fail "resume (rc $RC)"
check "resumed weights == continuous (student + teacher, <= 1e-6)" $PY -c "
import sys, torch
for f in ('final.pth', 'teacher_8.pth'):
    a = torch.load(sys.argv[1] + '/' + f); b = torch.load(sys.argv[2] + '/' + f)
    d = max((a[k].double() - b[k].double()).abs().max().item() for k in a if a[k].is_floating_point())
    print(f, d)
    if d > 1e-6: sys.exit(1)" "$CONT" "$RES"
check "resumed train_log losses == continuous" $PY -c "
import csv, sys
a = list(csv.DictReader(open(sys.argv[1]))); b = list(csv.DictReader(open(sys.argv[2])))
ks = ['iter', 'L_sup', 'L_u', 'lambda_u', 'frac_conf', 'w_mean', 'kish', 'frac_conf_wrong', 'frac_unconf_right', 'lr_head', 'ema_a']
sys.exit(0 if [[r[k] for k in ks] for r in a] == [[r[k] for k in ks] for r in b] else 1)" "$CONT/train_log.csv" "$RES/train_log.csv"
check "config.json records the resume" $PY -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))['resumes'][0]['from_iter']==5 else 1)" "$RES/config.json"
setroot blocked
STOP_AFTER_ITERS=3 $RB 1/8 --iters 8 --eval_every 4 > "$W/blk1.log" 2>&1
TAU=0.9 $RB 1/8 --iters 8 --eval_every 4 > "$W/blk2.log" 2>&1; RC=$?
[[ $RC -eq 2 ]] && grep -q "resume blocked" "$W/blk2.log" && pass "resume with a different config (tau) is blocked" || fail "blocked resume (rc $RC)"
$RB 1/8 --iters 8 --eval_every 4 --oracle none --force > "$W/blk3.log" 2>&1
grep -q "FORCE=1 ignored" "$W/blk3.log" && pass "--force on an UNFINISHED run is ignored (resumes)" || fail "--force on unfinished run"

echo "== 8. session time limit -> save + exit 3 -> same command resumes =="
setroot session
# mechanism only (the stop DECISION is unit-tested with simulated clocks in test_session.py): a budget of ~1 min,
# counted from the call as on Kaggle, cannot hold 30 iterations + an eval -> stop with last.pth, exit 3
MAX_SESSION_HOURS=0.018 SAFETY_MIN=0 $RB 1/8 --iters 30 --eval_every 15 --oracle none > "$W/sess1.log" 2>&1; RC=$?
SD="$OUT_ROOT/1_8_s0/mt_none/it30/seed0"
IT=$(jget "$SD/progress.json" "d['iter']" 2>/dev/null)
[[ $RC -eq 3 && -f "$SD/last.pth" && -n "$IT" && "$IT" -lt 30 ]] && grep -q "save and stop for resume" "$SD/log.txt" \
    && pass "time limit reached at iter $IT: last.pth + exit 3" || fail "time limit (rc $RC)"
$RB 1/8 --iters 30 --eval_every 15 --oracle none > "$W/sess2.log" 2>&1; RC=$?
[[ $RC -eq 0 && -f "$SD/final_eval.json" ]] && pass "same command next session: resumed from $IT and finished" || fail "resume after time limit (rc $RC)"

echo "== 9. package =="
bash tools/make_kaggle_package.sh "$W/mt_oem.zip" > "$W/pkg.log" 2>&1 && $PY -c "
import zipfile,sys; n=zipfile.ZipFile(sys.argv[1]).namelist()
sys.exit(0 if 'mt_oem_arbiter/run_baseline.sh' in n and not any(x.endswith('.pth') for x in n) else 1)" "$W/mt_oem.zip" \
    && pass "mt_oem.zip (code only, from HEAD)" || fail "package"

echo "======================================================================"
echo "passed $NPASS, failed $FAIL"
exit $FAIL
