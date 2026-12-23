#!/bin/bash
# DAWF and TAU080 on top of baseline B (spec train DAWF tau080, section 8). One command per Kaggle session:
#   STAGE=check  bash run_dawf.sh    # step A (CPU tests T1-T13), B (fixed 0.95 vs B, 300 it), C (dawf 300 it)
#   STAGE=dawf   bash run_dawf.sh    # main run 1  -> exp/oem_mt/1_8_s0/mt_dawf/it20000/seed0
#   STAGE=tau080 bash run_dawf.sh    # main run 2  -> exp/oem_mt/1_8_s0/mt_tau080/it20000/seed0
#   STAGE=all    bash run_dawf.sh    # (default) check -> dawf -> tau080 -> collect
# Exit 0 everything requested is done | 3 session ended: Save Version, attach the output, run the SAME command |
#      4 stop rule (NaN / collapse / OOM / check failed) | 2 inputs or configuration | 1 other error.
# Layout (/kaggle/working = WORK_DIR): exp/oem_mt/1_8_s0/mt_<name>/it<ITERS>/seed<SEED>/, check/ (step B/C run dirs +
# check_passed.json), dawf_lists/ (design.txt, probe, cities), results_dawf/, session_status.json.

STAGE=${STAGE:-all}
WORK_DIR=${WORK_DIR:-/kaggle/working}
SEARCH_ROOT=${SEARCH_ROOT:-/kaggle/input}
OUT_ROOT=${OUT_ROOT:-$WORK_DIR/exp/oem_mt}
CHECK_ROOT=${CHECK_ROOT:-$WORK_DIR/check}
LISTS_DIR=${LISTS_DIR:-$WORK_DIR/dawf_lists}
RESULTS_DIR=${RESULTS_DIR:-$WORK_DIR/results_dawf}
RESTORE_DIR=${RESTORE_DIR:-auto}          # auto | none | <dir>
CHECK_ITERS=${CHECK_ITERS:-300}           # steps B and C (lr schedule still ITERS)
REGRESS_CHECKPOINTS=${REGRESS_CHECKPOINTS:-50,100,150,200,250,300}   # step B: iterations compared with B
REQUIRE_CHECK=${REQUIRE_CHECK:-1}         # 1 = dawf / tau080 only after a passed check with the same code md5
SKIP_TESTS=${SKIP_TESTS:-0}               # 1 = skip step A (development only; check_passed.json records it)
ALLOW_MD5_MISMATCH=${ALLOW_MD5_MISMATCH:-0}   # fake-data tests only
export ITERS=${ITERS:-20000} SEED=${SEED:-0} SPLIT=${SPLIT:-1_8} SPLIT_SEED=${SPLIT_SEED:-0}
export EVAL_EVERY_ITERS=${EVAL_EVERY_ITERS:-2000} ORACLE=${ORACLE:-none}
export STATS_M=${STATS_M:-0.99} MIN_GROUP=${MIN_GROUP:-10} SHADOW_STATS=${SHADOW_STATS:-1}
export DIAG_EVERY=${DIAG_EVERY:-500} DIAG_N=${DIAG_N:-50}
export SESSION_START=${SESSION_START:-$(date +%s)}    # one clock for every run of this session
export WORK_DIR OUT_ROOT

set -uo pipefail
cd "$(dirname "$0")" || exit 2
source tools/common.sh            # die / log / mt_defaults of B (sourced, not modified)
mt_defaults
export PY DEVICE
[[ "$STAGE" =~ ^(check|dawf|tau080|all|collect)$ ]] || die "STAGE must be check | dawf | tau080 | all | collect"
[[ "$ORACLE" == none ]] || die "ORACLE='$ORACLE': spec DAWF requires ORACLE=none"
mkdir -p "$WORK_DIR" "$LISTS_DIR"

# ------------------------------------------------------------------ setup ------------------------------------------
for mod in tifffile matplotlib yaml; do
    $PY -c "import $mod" 2>/dev/null || { pkg=$mod; [[ $mod == yaml ]] && pkg=pyyaml; log "installing $pkg"; $PY -m pip install -q "$pkg" || die "pip install $pkg failed"; }
done
$PY tools/check_env.py --search_root "$SEARCH_ROOT" --work_dir "$WORK_DIR"
if [[ "$DEVICE" == cuda ]]; then
    NGPU=$($PY tools/check_env.py --gpu_count) || die "PyTorch not importable"
    [[ "$NGPU" -ge 1 ]] || die "no GPU visible (Kaggle: Accelerator = GPU T4 x2)"
else
    NGPU=1
fi
export NGPU

# previous session's DAWF output (never mt_none)
$PY dawf_tools/restore_output_dawf.py --restore_dir "$RESTORE_DIR" --search_root "$SEARCH_ROOT" \
    --work_dir "$WORK_DIR" || die "restore failed (see above)"

# inputs (B's split / partitions / data / pretrained / design.txt) + md5 checks
FI_ARGS=(--search_root "$SEARCH_ROOT" --report "$WORK_DIR/dawf_inputs.json" --design_out "$LISTS_DIR")
[[ "$ALLOW_MD5_MISMATCH" == 1 ]] && FI_ARGS+=(--allow_md5_mismatch)
[[ -n "${DATA_ROOT:-}" ]] && FI_ARGS+=(--data_root "$DATA_ROOT")
[[ -n "${PRETRAINED_DIR:-}" ]] && FI_ARGS+=(--pretrained "$(find "$PRETRAINED_DIR" -name resnet101.pth | sort | head -n 1)")
FI_OUT=$($PY dawf_tools/find_inputs.py "${FI_ARGS[@]}") || die "find_inputs: thiếu input hoặc md5 khác -> DỪNG, hỏi Huan (spec 10)"
eval "$FI_OUT"
PTH=$PRETRAINED
export DATA_ROOT PTH LABELED_LIST UNLABELED_LIST VAL_LIST SPLIT_INFO DESIGN_LIST
$PY tools/check_pretrained.py --path "$PTH" --arch resnet101 || die "pretrained weights rejected (< 95% keys)"

# cities (seen / unseen) like B's common.sh, written into LISTS_DIR (inputs are read-only)
export CITIES_JSON="$LISTS_DIR/cities_${SPLIT}.json"
$PY -m mt_oem.data.cities --part_dir "$(dirname "$LABELED_LIST")" --val_list "$VAL_LIST" --out "$CITIES_JSON" \
    || die "cannot extract the cities from the file names"
# probe = first DIAG_N lines of design.txt (never confirm.txt)
PROBE_LIST=$($PY -c "import sys; from mt_dawf.probe_data import probe_list; print(probe_list(sys.argv[1], int(sys.argv[2]), sys.argv[3]))" \
    "$DESIGN_LIST" "$DIAG_N" "$LISTS_DIR") || die "cannot build the probe list"
$PY -c "import sys; from mt_dawf.probe_data import assert_probe_safe; print(assert_probe_safe(*sys.argv[1:6], data_root=sys.argv[6]))" \
    "$PROBE_LIST" "$UNLABELED_LIST" "$LABELED_LIST" "$VAL_LIST" "$DESIGN_LIST" "$DATA_ROOT" || die "probe list unsafe (spec 6)"
export PROBE_LIST
CODE_MD5=$($PY -m mt_dawf.codehash) || die "code md5"
log "================================================================"
log "STAGE $STAGE | GPUs $NGPU ($DEVICE) | ITERS $ITERS | seed $SEED | code md5 $CODE_MD5"
log "data $DATA_ROOT | B run ${B_RUN_DIR:-?} | design $DESIGN_LIST ($DESIGN_SOURCE) | probe $PROBE_LIST"
for f in "$LABELED_LIST" "$UNLABELED_LIST" "$VAL_LIST" "$DESIGN_LIST" "$PROBE_LIST"; do
    log "  md5 $(basename "$f") = $($PY -c "import hashlib,sys; print(hashlib.md5(open(sys.argv[1],'rb').read()).hexdigest())" "$f") ($(grep -c . "$f") lines)"
done
log "================================================================"

session_status() {   # <stage> <rc> [iter]
    $PY - "$WORK_DIR/session_status.json" "$1" "$2" "${3:-}" "$CODE_MD5" <<'PYEOF'
import json, os, sys, time
p, stage, rc, it, md5 = sys.argv[1:6]
d = json.load(open(p)) if os.path.exists(p) else {}
d.setdefault('stages', {})[stage] = {'rc': int(rc), 'iter': it or None, 'time': time.strftime('%Y-%m-%d %H:%M:%S'),
                                     'code_md5': md5}
d['last_stage'], d['last_rc'] = stage, int(rc)
json.dump(d, open(p, 'w'), indent=2)
PYEOF
}

not_done_msg() {   # <run dir>
    local it
    it=$($PY -c "import json,sys; print(json.load(open(sys.argv[1])).get('iter'))" "$1/progress.json" 2>/dev/null || echo '?')
    log "################################################################"
    log "CHƯA XONG – gắn output version này làm input rồi Save Version lại"
    log "(run $(basename "$(dirname "$(dirname "$1")")") dừng ở iteration $it / $ITERS; phiên sau chạy lại ĐÚNG lệnh này)"
    log "################################################################"
}

# ------------------------------------------------------------------ stages -----------------------------------------
check_ok() {   # check_passed.json exists and was made by this code
    [[ -f "$CHECK_ROOT/check_passed.json" ]] && $PY -c "import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d.get('ok') and d.get('code_md5')==sys.argv[2] else 1)" \
        "$CHECK_ROOT/check_passed.json" "$CODE_MD5"
}

stage_check() {
    if check_ok; then
        log "check: đã đạt trước đó với cùng code md5 ($CHECK_ROOT/check_passed.json) -> bỏ qua"
        return 0
    fi
    mkdir -p "$CHECK_ROOT"
    rm -f "$CHECK_ROOT/check_passed.json"
    local A=skipped B=fail C=fail rc
    # A. CPU tests T1-T13
    if [[ "$SKIP_TESTS" == 1 ]]; then
        log "check A: SKIP_TESTS=1 (development only)"
    else
        log "check A: CPU tests (tests_dawf) -> $CHECK_ROOT/tests_A.log"
        if [[ -f tests_dawf/run_cpu_tests.sh ]]; then
            bash tests_dawf/run_cpu_tests.sh > "$CHECK_ROOT/tests_A.log" 2>&1; rc=$?
        elif [[ -d tests_dawf ]]; then
            CUDA_VISIBLE_DEVICES="" $PY -m pytest -q -p no:cacheprovider tests_dawf > "$CHECK_ROOT/tests_A.log" 2>&1; rc=$?
        else
            echo "tests_dawf/ missing" > "$CHECK_ROOT/tests_A.log"; rc=1
        fi
        tail -n 25 "$CHECK_ROOT/tests_A.log"; cp -f TEST_REPORT.md "$CHECK_ROOT/TEST_REPORT.md" 2>/dev/null || true
        if [[ $rc -eq 0 ]]; then A=pass; else A=fail; log "check A: TRƯỢT (xem $CHECK_ROOT/tests_A.log) -> dừng, báo Huan"; fi
    fi
    # B. fixed 0.95, CHECK_ITERS iterations, ITERS lr schedule, vs B's train_log.csv
    if [[ "$A" != fail ]]; then
        log "check B: fixed TAU=0.95, $CHECK_ITERS iterations (lr schedule $ITERS) vs B"
        OUT_ROOT="$CHECK_ROOT" COST_SIZES="${CHECK_COST_SIZES:-512}" WEIGHT_RULE=fixed TAU=0.95 TRIAL=1 TRIAL_ITERS="$CHECK_ITERS" bash dawf_tools/run_one.sh; rc=$?
        local DB="$CHECK_ROOT/${SPLIT}_s${SPLIT_SEED}/mt_fixed095/it$ITERS/seed$SEED/trial"
        if [[ $rc -eq 0 ]] && $PY dawf_tools/regress_vs_B.py --ours "$DB" --b_run "$B_RUN_DIR" \
                --checkpoints "$REGRESS_CHECKPOINTS" --out "$CHECK_ROOT/step_B.json"; then
            B=pass
        else
            log "check B: TRƯỢT (rc $rc) -> dừng, báo Huan"
        fi
    fi
    # C. dawf, CHECK_ITERS iterations
    if [[ "$A" != fail && "$B" == pass ]]; then
        log "check C: dawf, $CHECK_ITERS iterations"
        OUT_ROOT="$CHECK_ROOT" COST_SIZES="${CHECK_COST_SIZES:-512}" WEIGHT_RULE=dawf TRIAL=1 TRIAL_ITERS="$CHECK_ITERS" bash dawf_tools/run_one.sh; rc=$?
        local DC="$CHECK_ROOT/${SPLIT}_s${SPLIT_SEED}/mt_dawf/it$ITERS/seed$SEED/trial"
        $PY -m mt_dawf.viz "$DC" > /dev/null 2>&1 || true
        if [[ $rc -eq 0 ]] && $PY dawf_tools/probe_check.py --run "$DC" --iters "$ITERS" --eval_every "$EVAL_EVERY_ITERS" \
                --diag_every "${PROJ_DIAG_EVERY:-$DIAG_EVERY}" --min_rise "${CHECK_C_MIN_RISE:-0.05}" --out "$CHECK_ROOT/step_C.json"; then
            C=pass
        else
            log "check C: TRƯỢT (rc $rc) -> dừng, báo Huan"
        fi
    fi
    $PY - "$CHECK_ROOT" "$CODE_MD5" "$A" "$B" "$C" <<'PYEOF'
import json, os, sys, time
root, md5, A, B, C = sys.argv[1:6]
ok = A in ('pass', 'skipped') and B == 'pass' and C == 'pass'
rep = {'ok': ok, 'code_md5': md5, 'A_tests': A, 'B_regression': B, 'C_dawf_trial': C,
       'time': time.strftime('%Y-%m-%d %H:%M:%S')}
for k in ('step_B', 'step_C'):
    p = os.path.join(root, k + '.json')
    if os.path.exists(p):
        rep[k] = json.load(open(p, encoding='utf-8'))
json.dump(rep, open(os.path.join(root, 'check_passed.json' if ok else 'check_failed.json'), 'w', encoding='utf-8'),
          indent=2, ensure_ascii=False)
print('[mt] check: A %s | B %s | C %s -> %s' % (A, B, C, 'ĐẠT' if ok else 'TRƯỢT'))
PYEOF
    check_ok && return 0
    return 4
}

stage_run() {   # <dawf|tau080>
    local name=$1 rc rd
    if [[ "$REQUIRE_CHECK" == 1 ]] && ! check_ok; then
        log "$name: chưa có check_passed.json với code md5 $CODE_MD5 -> chạy STAGE=check trước (hoặc REQUIRE_CHECK=0)"
        return 4
    fi
    rd="$OUT_ROOT/${SPLIT}_s${SPLIT_SEED}/mt_$name/it$ITERS/seed$SEED"
    if [[ "$name" == dawf ]]; then
        WEIGHT_RULE=dawf bash dawf_tools/run_one.sh; rc=$?
    else
        WEIGHT_RULE=fixed TAU=0.80 bash dawf_tools/run_one.sh; rc=$?
    fi
    $PY -m mt_dawf.viz "$rd" > /dev/null 2>&1 || true
    session_status "$name" "$rc" "$($PY -c "import json,sys; print(json.load(open(sys.argv[1])).get('iter'))" "$rd/progress.json" 2>/dev/null)"
    [[ $rc -eq 3 ]] && not_done_msg "$rd"
    return $rc
}

stage_collect() {
    $PY dawf_tools/collect_results_dawf.py --b_run "${B_RUN_DIR:-}" \
        --dawf_run "$OUT_ROOT/${SPLIT}_s${SPLIT_SEED}/mt_dawf/it$ITERS/seed$SEED" \
        --tau080_run "$OUT_ROOT/${SPLIT}_s${SPLIT_SEED}/mt_tau080/it$ITERS/seed$SEED" \
        --out "$RESULTS_DIR" || log "collect_results_dawf.py failed (non-fatal)"
    return 0
}

RC=0
case $STAGE in
    check)   stage_check; RC=$?; session_status check $RC ;;
    dawf)    stage_run dawf; RC=$? ;;
    tau080)  stage_run tau080; RC=$? ;;
    collect) stage_collect ;;
    all)
        stage_check; RC=$?; session_status check $RC
        if [[ $RC -eq 0 ]]; then stage_run dawf; RC=$?; fi
        if [[ $RC -eq 0 ]]; then stage_run tau080; RC=$?; fi
        stage_collect
        ;;
esac
case $RC in
    0) log "XONG: STAGE $STAGE" ;;
    3) log "STAGE $STAGE: hết giờ phiên -> CHƯA XONG – gắn output version này làm input rồi Save Version lại" ;;
    *) log "STAGE $STAGE dừng với mã $RC: xem log ở trên; báo Huan" ;;
esac
exit $RC
