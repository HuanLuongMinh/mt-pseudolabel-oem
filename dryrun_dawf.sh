#!/bin/bash
# Dry run of the DAWF pipeline (DESIGN 7). Writes ONLY into $DRYRUN_DIR (never exp/ or check/).
#   bash dryrun_dawf.sh                      # Kaggle: real inputs, CPU tests, 30 it fixed 0.95 + 30 it dawf on GPU
#   DRYRUN_FAKE=1 DEVICE=cpu bash dryrun_dawf.sh   # anywhere: fake data (tools/tests/make_fake_oem.py), CPU
# The dawf run is cut in two (stop at 15, resume to 30) to exercise last.pth + dawf_state. Then the Save-Version path
# is exercised into $DRYRUN_DIR only: `STAGE=check bash run_dawf.sh` (CHECK_ITERS=50, step B vs B at iteration 50),
# restore_output_dawf.py --dry_run and collect_results_dawf.py. Fake mode builds a fake B run (50 trial iterations of
# B's own trainer) so find_inputs / regress_vs_B have a consistent reference; step C fails there by design (random
# teacher: t* clamped at 1) and is reported as WARN.
# Prints ĐẠT / TRƯỢT per check; exit code = number of failures (2 if the setup itself fails).

DRYRUN_FAKE=${DRYRUN_FAKE:-0}
DRYRUN_ITERS=${DRYRUN_ITERS:-30}
SKIP_TESTS=${SKIP_TESTS:-0}
ALLOW_MD5_MISMATCH=${ALLOW_MD5_MISMATCH:-0}
set -uo pipefail
cd "$(dirname "$0")" || exit 2
source tools/common.sh
if [[ "$DRYRUN_FAKE" == 1 ]]; then
    export DEVICE=${DEVICE:-cpu}
    DRYRUN_DIR=${DRYRUN_DIR:-dryrun}
else
    DRYRUN_DIR=${DRYRUN_DIR:-/kaggle/working/dryrun}
fi
mt_defaults
export PY DEVICE
SEARCH_ROOT=${SEARCH_ROOT:-/kaggle/input}
[[ "$(basename "$DRYRUN_DIR")" == *dryrun* ]] || die "DRYRUN_DIR='$DRYRUN_DIR': its name must contain 'dryrun' (it is wiped)"
rm -rf "$DRYRUN_DIR"; mkdir -p "$DRYRUN_DIR"
DRYRUN_DIR=$(cd "$DRYRUN_DIR" && pwd)
export WORK_DIR="$DRYRUN_DIR" OUT_ROOT="$DRYRUN_DIR/exp/oem_mt"
LISTS="$DRYRUN_DIR/lists"; mkdir -p "$LISTS"
FAIL=0
pass() { echo "ĐẠT    $*"; }
fail() { echo "TRƯỢT  $*"; FAIL=$((FAIL + 1)); }

# ------------------------------------------------------------------ inputs -----------------------------------------
if [[ "$DRYRUN_FAKE" == 1 ]]; then
    log "fake data -> $DRYRUN_DIR/input"
    $PY tools/tests/make_fake_oem.py --out "$DRYRUN_DIR/input" --size 128 > /dev/null || die "make_fake_oem failed"
    # partitions + B run inside the fake search root, laid out like B's Kaggle output (find_inputs finds them)
    FAKE_B="$DRYRUN_DIR/input/b_output"
    PL=$($PY tools/prepare_oem.py --split 1_8 --split_seed 0 --search_root "$DRYRUN_DIR/input" \
        --part_root "$FAKE_B/partitions/oem" --expect "") || die "prepare_oem failed"
    PART_DIR=$(grep '^PART_DIR=' <<< "$PL" | tail -n 1 | cut -d= -f2-)
    export LABELED_LIST="$PART_DIR/labeled.txt" UNLABELED_LIST="$PART_DIR/unlabeled.txt"
    export VAL_LIST="$FAKE_B/partitions/oem/val.txt" SPLIT_INFO="$PART_DIR/split_info.json"
    export DATA_ROOT=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['data_root'])" "$SPLIT_INFO")
    export PTH="$DRYRUN_DIR/input/model_lab/resnet101.pth"
    MD=$($PY dawf_tools/make_design.py --unlabeled "$UNLABELED_LIST" --out_dir "$LISTS" --allow_md5_mismatch) \
        || die "make_design failed"
    export DESIGN_LIST=$(grep '^DESIGN_LIST=' <<< "$MD" | tail -n 1 | cut -d= -f2-)
    export CROP_SIZE=${CROP_SIZE:-64} NUM_WORKERS=${NUM_WORKERS:-0} COST_SIZES=${COST_SIZES:-64}
    export COLLAPSE_FRAC=${COLLAPSE_FRAC:-1.01} EXPECT_COUNTS_DAWF=""
    export DIAG_EVERY=${DIAG_EVERY:-10} CHECK_COST_SIZES=64
    B_RUN_DIR="$FAKE_B/exp/oem_mt/1_8_s0/mt_none/it20000/seed0"
    log "fake B run (B's trainer, 50 trial iterations, lr schedule 20000) -> $B_RUN_DIR"
    $PY -m mt_oem.data.cities --part_dir "$PART_DIR" --val_list "$VAL_LIST" --out "$DRYRUN_DIR/fakeB_cities.json" > /dev/null
    $PY -m mt_oem.engine.train --data_root "$DATA_ROOT" --labeled_list "$LABELED_LIST" --unlabeled_list "$UNLABELED_LIST" \
        --val_list "$VAL_LIST" --split_info "$SPLIT_INFO" --cities_json "$DRYRUN_DIR/fakeB_cities.json" \
        --save_path "$B_RUN_DIR" --split 1_8 --iters 20000 --trial_iters 50 --crop_size "$CROP_SIZE" --num_workers 0 \
        --device "$DEVICE" --pretrained "$PTH" --collapse_frac 1.01 --cost_sizes 64 > "$DRYRUN_DIR/fakeB.log" 2>&1 \
        || die "fake B run failed (see $DRYRUN_DIR/fakeB.log)"
else
    FI_ARGS=(--search_root "$SEARCH_ROOT" --report "$DRYRUN_DIR/dawf_inputs.json" --design_out "$LISTS")
    [[ "$ALLOW_MD5_MISMATCH" == 1 ]] && FI_ARGS+=(--allow_md5_mismatch)
    FI_OUT=$($PY dawf_tools/find_inputs.py "${FI_ARGS[@]}")
    if [[ $? -ne 0 ]]; then fail "inputs (find_inputs.py: thiếu input hoặc md5 khác)"; exit 2; fi
    eval "$FI_OUT"
    pass "inputs: data, pretrained, B run, split md5, design.txt ($DESIGN_SOURCE)"
    export DATA_ROOT LABELED_LIST UNLABELED_LIST VAL_LIST SPLIT_INFO DESIGN_LIST PTH=$PRETRAINED
    $PY tools/check_pretrained.py --path "$PTH" --arch resnet101 > /dev/null && pass "resnet101.pth" || fail "resnet101.pth"
    export DIAG_EVERY=${DIAG_EVERY:-10}
fi
if [[ "$DEVICE" == cuda ]]; then
    NGPU=$($PY tools/check_env.py --gpu_count) || die "PyTorch not importable"
else
    NGPU=1
fi
export NGPU
export CITIES_JSON="$LISTS/cities_1_8.json"
$PY -m mt_oem.data.cities --part_dir "$(dirname "$LABELED_LIST")" --val_list "$VAL_LIST" --out "$CITIES_JSON" > /dev/null \
    || die "cities"
export DIAG_N=${DIAG_N:-50}
export PROBE_LIST=$($PY -c "import sys; from mt_dawf.probe_data import probe_list; print(probe_list(sys.argv[1], int(sys.argv[2]), sys.argv[3]))" \
    "$DESIGN_LIST" "$DIAG_N" "$LISTS") || die "probe list"
pass "probe list $PROBE_LIST ($(grep -c . "$PROBE_LIST") images)"

# ------------------------------------------------------------------ CPU tests ---------------------------------------
if [[ "$SKIP_TESTS" == 1 ]]; then
    echo "SKIP   CPU tests (SKIP_TESTS=1)"
elif [[ -f tests_dawf/run_cpu_tests.sh ]]; then
    bash tests_dawf/run_cpu_tests.sh > "$DRYRUN_DIR/tests.log" 2>&1 && pass "CPU tests (tests_dawf)" || fail "CPU tests (see $DRYRUN_DIR/tests.log)"
elif [[ -d tests_dawf ]]; then
    CUDA_VISIBLE_DEVICES="" $PY -m pytest -q -p no:cacheprovider tests_dawf > "$DRYRUN_DIR/tests.log" 2>&1 \
        && pass "CPU tests: $(tail -n 1 "$DRYRUN_DIR/tests.log")" || fail "CPU tests: $(tail -n 1 "$DRYRUN_DIR/tests.log")"
else
    fail "CPU tests: tests_dawf/ missing"
fi

# ------------------------------------------------------------------ short runs --------------------------------------
export ITERS=${ITERS:-20000} SEED=0 SPLIT=1_8 SPLIT_SEED=0 SESSION_START=$(date +%s)
RD() { echo "$OUT_ROOT/1_8_s0/mt_$1/it$ITERS/seed0"; }
status() { $PY -c "import json,sys; print(json.load(open(sys.argv[1]))['code'])" "$1/run_status.json" 2>/dev/null || echo none; }
logcheck() {   # <run dir> <need t*: 0|1> -> 0 if train_log has finite losses (and t*) up to DRYRUN_ITERS
    $PY - "$1/train_log.csv" "$2" "$DRYRUN_ITERS" <<'PYEOF'
import csv, math, sys
rows = list(csv.DictReader(open(sys.argv[1])))
need_t, last = sys.argv[2] == '1', int(sys.argv[3])
ok = rows and int(rows[-1]['iter']) == last
for r in rows:
    vals = [r['L_sup'], r['L_u']] + ([r['t_star']] if need_t else [])
    ok = ok and all(v != '' and math.isfinite(float(v)) for v in vals)
print('rows %d, last iter %s, last t* %s' % (len(rows), rows[-1]['iter'] if rows else None, rows[-1].get('t_star') if rows else None))
sys.exit(0 if ok else 1)
PYEOF
}

log "fixed TAU=0.95, $DRYRUN_ITERS iterations"
WEIGHT_RULE=fixed TAU=0.95 STOP_AFTER_ITERS=$DRYRUN_ITERS bash dawf_tools/run_one.sh > "$DRYRUN_DIR/fixed095.log" 2>&1
D=$(RD fixed095); S=$(status "$D")
[[ "$S" == 3 || "$S" == 0 ]] && logcheck "$D" 1 && pass "fixed 0.95: $DRYRUN_ITERS it, no NaN, shadow t* logged" \
    || fail "fixed 0.95 (status $S, log $DRYRUN_DIR/fixed095.log)"

HALF=$((DRYRUN_ITERS / 2))
log "dawf: $HALF iterations, stop, resume to $DRYRUN_ITERS"
WEIGHT_RULE=dawf STOP_AFTER_ITERS=$HALF bash dawf_tools/run_one.sh > "$DRYRUN_DIR/dawf_a.log" 2>&1
D=$(RD dawf); S1=$(status "$D")
WEIGHT_RULE=dawf STOP_AFTER_ITERS=$DRYRUN_ITERS bash dawf_tools/run_one.sh > "$DRYRUN_DIR/dawf_b.log" 2>&1
S2=$(status "$D")
[[ "$S1" == 3 ]] && grep -q "state restored at iter $HALF" "$DRYRUN_DIR/dawf_b.log" && pass "dawf resume at $HALF (dawf_state restored)" \
    || fail "dawf resume (status $S1, logs dawf_a.log / dawf_b.log)"
[[ "$S2" == 3 || "$S2" == 0 ]] && logcheck "$D" 1 && pass "dawf: $DRYRUN_ITERS it, no NaN, t* finite" \
    || fail "dawf (status $S2, log $DRYRUN_DIR/dawf_b.log)"
[[ -s "$D/diag_log.csv" ]] && pass "diag_log.csv ($(($(wc -l < "$D/diag_log.csv") - 1)) rows)" || fail "diag_log.csv missing"
$PY -m mt_dawf.viz "$D" > /dev/null 2>&1 && pass "figures (mt_dawf.viz)" || echo "WARN   mt_dawf.viz failed (non-fatal)"
rm -f "$(RD fixed095)/last.pth" "$(RD dawf)/last.pth"
# t* trajectory of the dawf run (WARN only: 30 iterations, shape of spec 4.1 not required here)
$PY - "$D/train_log.csv" <<'PYEOF'
import csv, sys
ts = [(int(r['iter']), float(r['t_star'])) for r in csv.DictReader(open(sys.argv[1])) if r.get('t_star')]
print('       dawf t* (it: t*): ' + ', '.join('%d: %.4f' % x for x in ts))
if ts and not (min(t for _, t in ts) < 0.6):
    print('WARN   t* never below 0.6 in the dry run (fake data: random teacher -> clamp at 1 is expected)')
PYEOF

# ------------------------------------------------------------------ Save-Version path ------------------------------
log "run_dawf.sh STAGE=check (CHECK_ITERS=50, tests skipped: already run above) -> $DRYRUN_DIR/check"
# 50 iterations: t* has fallen to the clamp and only starts to rise (Kaggle 2026-12-23: 0.125 -> 0.161), so the mini
# check asks for a rise > 0.01; the real step C (300 iterations) keeps 0.05. Hours are projected with the real diag
# cadence (500), not the dry run's 10.
FAKE_FLAGS=()
[[ "$DRYRUN_FAKE" == 1 ]] && FAKE_FLAGS=(ALLOW_MD5_MISMATCH=1 SEARCH_ROOT="$DRYRUN_DIR/input")
env "${FAKE_FLAGS[@]}" WORK_DIR="$DRYRUN_DIR" OUT_ROOT="$DRYRUN_DIR/exp/oem_mt" CHECK_ROOT="$DRYRUN_DIR/check" \
    LISTS_DIR="$DRYRUN_DIR/dawf_lists" RESULTS_DIR="$DRYRUN_DIR/results_dawf" RESTORE_DIR=none CHECK_ITERS=50 \
    REGRESS_CHECKPOINTS=50 CHECK_C_MIN_RISE=0.01 PROJ_DIAG_EVERY=500 SKIP_TESTS=1 STAGE=check bash run_dawf.sh > "$DRYRUN_DIR/run_dawf_check.log" 2>&1
RC=$?
grep -E "KẾT QUẢ|check: A|t\* trajectory|s/iter" "$DRYRUN_DIR/run_dawf_check.log" | sed 's/^/       /'
if [[ "$DRYRUN_FAKE" == 1 ]]; then
    $PY -c "import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d['B_regression']=='pass' and d.get('step_C') else 1)" \
        "$DRYRUN_DIR/check/check_failed.json" 2>/dev/null \
        && pass "run_dawf.sh STAGE=check: setup, step B vs fake B, step C ran (C TRƯỢT expected on fake data)" \
        || { [[ $RC -eq 0 ]] && pass "run_dawf.sh STAGE=check" || fail "run_dawf.sh STAGE=check (rc $RC, $DRYRUN_DIR/run_dawf_check.log)"; }
else
    [[ $RC -eq 0 && -f "$DRYRUN_DIR/check/check_passed.json" ]] && pass "run_dawf.sh STAGE=check (A skipped, B, C) in dryrun/" \
        || fail "run_dawf.sh STAGE=check (rc $RC, $DRYRUN_DIR/run_dawf_check.log)"
fi
SR="$SEARCH_ROOT"; [[ "$DRYRUN_FAKE" == 1 ]] && SR="$DRYRUN_DIR/input"
$PY dawf_tools/restore_output_dawf.py --dry_run --restore_dir auto --search_root "$SR" \
    --work_dir "$DRYRUN_DIR/restore_probe" > "$DRYRUN_DIR/restore_probe.log" 2>&1 \
    && pass "restore_output_dawf.py --dry_run" || fail "restore_output_dawf.py --dry_run (see $DRYRUN_DIR/restore_probe.log)"
$PY dawf_tools/collect_results_dawf.py --b_run "$B_RUN_DIR" --out "$DRYRUN_DIR/collect" > "$DRYRUN_DIR/collect.log" 2>&1 \
    && pass "collect_results_dawf.py (B only)" || echo "WARN   collect_results_dawf.py failed (non-fatal, see $DRYRUN_DIR/collect.log)"
echo "================================================================"
if [[ $FAIL -eq 0 ]]; then echo "DRY RUN: ĐẠT (outputs in $DRYRUN_DIR)"; else echo "DRY RUN: TRƯỢT ($FAIL check(s))"; fi
exit $FAIL
