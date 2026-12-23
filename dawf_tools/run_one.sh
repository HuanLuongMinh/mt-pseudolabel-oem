#!/bin/bash
# ONE DAWF / fixed-threshold run (analogue of B's tools/run.sh). Normally called by ../run_dawf.sh or ../dryrun_dawf.sh,
# which set the inputs below; can be used alone when they are exported:
#   WEIGHT_RULE=dawf bash dawf_tools/run_one.sh
#   WEIGHT_RULE=fixed TAU=0.80 bash dawf_tools/run_one.sh
# Exit code (as B): 0 finished / trial done / already finished, 3 stopped for resume (run the same command again),
#                   4 stop rule (NaN, collapse, OOM), 2 configuration / data problem, 1 other error.
# Prints RUN_DIR=<dir> and SAVE_DIR=<dir> lines (callers grep them).

# ===== CẤU HÌNH (spec 5) — đổi bằng biến môi trường =====
WEIGHT_RULE=${WEIGHT_RULE:-dawf}          # fixed | dawf
TAU=${TAU:-0.95}                          # chỉ dùng khi fixed
STATS_M=${STATS_M:-0.99}
MIN_GROUP=${MIN_GROUP:-10}
SHADOW_STATS=${SHADOW_STATS:-1}
DIAG_EVERY=${DIAG_EVERY:-500}             # 0 = tắt
DIAG_N=${DIAG_N:-50}
ORACLE=${ORACLE:-none}                    # bắt buộc none
SPLIT=${SPLIT:-1_8}
SEED=${SEED:-0}
SPLIT_SEED=${SPLIT_SEED:-0}
ITERS=${ITERS:-20000}
EVAL_EVERY_ITERS=${EVAL_EVERY_ITERS:-2000}
TAU_HOST=${TAU_HOST:-0.95}                # tau của B (m_host, frac_conf, vùng eval) — không đổi
EMA=${EMA:-0.99}
LAMBDA_U=${LAMBDA_U:-1.0}
TRIAL=${TRIAL:-0}                         # 1 = TRIAL_ITERS iterations + 1 eval (lịch lr vẫn theo ITERS)
TRIAL_ITERS=${TRIAL_ITERS:-300}
FORCE=${FORCE:-0}
RUN_NAME=${RUN_NAME:-}                    # mặc định: dawf | tau080 | fixed095
# ----- hệ thống -----
BATCH_SIZE=${BATCH_SIZE:-2}
CROP_SIZE=${CROP_SIZE:-512}
NUM_WORKERS=${NUM_WORKERS:-2}
CKPT_EVERY_ITERS=${CKPT_EVERY_ITERS:-500}
MAX_OUTPUT_GB=${MAX_OUTPUT_GB:-18}
MAX_SESSION_HOURS=${MAX_SESSION_HOURS:-11.0}
SAFETY_MIN=${SAFETY_MIN:-20}
SESSION_START=${SESSION_START:-$(date +%s)}
LOG_EVERY=${LOG_EVERY:-50}
COLLAPSE_FRAC=${COLLAPSE_FRAC:-0.9}
COST_SIZES=${COST_SIZES:-512,1024}
STOP_AFTER_ITERS=${STOP_AFTER_ITERS:-0}
EXPECT_COUNTS_DAWF=${EXPECT_COUNTS_DAWF-287/2016/384}   # '' = no count check (fake data only)
EXTRA=${EXTRA:-}
# inputs (from run_dawf.sh / dryrun_dawf.sh):
#   DATA_ROOT PTH LABELED_LIST UNLABELED_LIST VAL_LIST SPLIT_INFO CITIES_JSON PROBE_LIST DESIGN_LIST OUT_ROOT
#   NGPU DEVICE WORK_DIR
# =======================================================

set -uo pipefail
cd "$(dirname "$0")/.." || exit 2
source tools/common.sh            # die / log / mt_defaults of B (sourced, not modified)
mt_defaults
WORK_DIR=${WORK_DIR:-$(dirname "$(dirname "$OUT_ROOT")")}
NGPU=${NGPU:-1}

[[ "$ORACLE" == none ]] || die "ORACLE='$ORACLE': spec DAWF requires ORACLE=none"
[[ "$WEIGHT_RULE" =~ ^(fixed|dawf)$ ]] || die "WEIGHT_RULE must be fixed or dawf (got '$WEIGHT_RULE')"
[[ "$TRIAL" =~ ^[01]$ ]] || die "TRIAL must be 0 or 1"
[[ "$FORCE" =~ ^[01]$ ]] || die "FORCE must be 0 or 1"
for v in DATA_ROOT PTH LABELED_LIST UNLABELED_LIST VAL_LIST SPLIT_INFO CITIES_JSON; do
    [[ -n "${!v:-}" ]] || die "$v is empty (run through run_dawf.sh / dryrun_dawf.sh)"
done
if [[ "$DIAG_EVERY" != 0 ]]; then
    [[ -n "${PROBE_LIST:-}" && -f "${PROBE_LIST:-}" ]] || die "DIAG_EVERY=$DIAG_EVERY but PROBE_LIST missing"
fi
SPLIT=${SPLIT//\//_}
SPLIT_TAG="${SPLIT}_s${SPLIT_SEED}"

if [[ -z "$RUN_NAME" ]]; then
    if [[ "$WEIGHT_RULE" == dawf ]]; then RUN_NAME=dawf
    else RUN_NAME=$($PY -c "import sys; t=round(float(sys.argv[1])*100); print('fixed095' if t==95 else 'tau%03d' % t)" "$TAU"); fi
fi
[[ "$RUN_NAME" == none ]] && die "RUN_NAME none is reserved for B (mt_none)"
RUN_DIR="$OUT_ROOT/$SPLIT_TAG/mt_$RUN_NAME/it$ITERS/seed$SEED"
SAVE_DIR=$RUN_DIR
TRIAL_ARGS=()
if [[ "$TRIAL" == 1 ]]; then
    SAVE_DIR="$RUN_DIR/trial"
    rm -rf "$SAVE_DIR"
    TRIAL_ARGS=(--trial_iters "$TRIAL_ITERS")
else
    DONE=0; STOPPED=0
    [[ -f "$RUN_DIR/final_eval.json" ]] && DONE=1
    [[ -f "$RUN_DIR/STOPPED_spec9.json" ]] && STOPPED=1
    if [[ "$FORCE" == 1 && ( $DONE == 1 || $STOPPED == 1 ) ]]; then
        OLD="${RUN_DIR}_old_$(date +%Y%m%d_%H%M%S)"
        mv "$RUN_DIR" "$OLD" || die "cannot rename $RUN_DIR"
        log "FORCE=1: previous run directory renamed (not deleted) -> $OLD"
    elif [[ "$FORCE" == 1 && -d "$RUN_DIR" ]]; then
        log "FORCE=1 ignored: $RUN_DIR is unfinished -> it resumes. To restart it, rename/delete it by hand."
    elif [[ $DONE == 1 ]]; then
        log "run đã xong, bỏ qua: $RUN_DIR/final_eval.json (FORCE=1 để chạy lại)"
        echo "RUN_DIR=$RUN_DIR"; echo "SAVE_DIR=$SAVE_DIR"
        exit 0
    elif [[ $STOPPED == 1 ]]; then
        log "run đã DỪNG theo quy tắc dừng: $(cat "$RUN_DIR/STOPPED_spec9.json")"
        log "không tự chạy tiếp. Báo Huan; chỉ chạy lại với FORCE=1 (thư mục cũ được giữ, đổi tên)."
        echo "RUN_DIR=$RUN_DIR"; echo "SAVE_DIR=$SAVE_DIR"
        exit 4
    fi
fi
mkdir -p "$SAVE_DIR"
cp "$CITIES_JSON" "$SAVE_DIR/" 2>/dev/null || true
echo "RUN_DIR=$RUN_DIR"
echo "SAVE_DIR=$SAVE_DIR"

log "================================================================"
log "DAWF run mt_$RUN_NAME | WEIGHT_RULE $WEIGHT_RULE$([[ $WEIGHT_RULE == fixed ]] && echo " TAU $TAU") | ITERS $ITERS | seed $SEED | GPUs $NGPU ($DEVICE)"
log "stats m $STATS_M, min_group $MIN_GROUP, shadow $SHADOW_STATS | diag every $DIAG_EVERY (n $DIAG_N)"
log "results -> $SAVE_DIR"
[[ "$TRIAL" == 1 ]] && log "TRIAL: $TRIAL_ITERS iterations (lr schedule of $ITERS) + 1 evaluation"
log "================================================================"

ARGS=(--config configs/oem.yaml --data_root "$DATA_ROOT"
      --labeled_list "$LABELED_LIST" --unlabeled_list "$UNLABELED_LIST" --val_list "$VAL_LIST"
      --split_info "$SPLIT_INFO" --cities_json "$CITIES_JSON"
      --save_path "$SAVE_DIR" --split "$SPLIT" --split_seed "$SPLIT_SEED" --oracle "$ORACLE"
      --iters "$ITERS" --eval_every "$EVAL_EVERY_ITERS" --ckpt_every "$CKPT_EVERY_ITERS" --seed "$SEED"
      --tau "$TAU_HOST" --ema "$EMA" --lambda_u "$LAMBDA_U" --batch_size "$BATCH_SIZE" --crop_size "$CROP_SIZE"
      --num_workers "$NUM_WORKERS" --device "$DEVICE" --pretrained "$PTH"
      --max_session_hours "$MAX_SESSION_HOURS" --safety_min "$SAFETY_MIN" --session_start "$SESSION_START"
      --log_every "$LOG_EVERY" --collapse_frac "$COLLAPSE_FRAC" --cost_sizes "$COST_SIZES"
      --stop_after_iters "$STOP_AFTER_ITERS"
      --output_root "$WORK_DIR" --max_output_gb "$MAX_OUTPUT_GB"
      --weight_rule "$WEIGHT_RULE" --tau_rule "$TAU" --stats_m "$STATS_M" --min_group "$MIN_GROUP"
      --shadow_stats "$SHADOW_STATS" --diag_every "$DIAG_EVERY" --diag_n "$DIAG_N"
      --probe_list "${PROBE_LIST:-}" --design_list "${DESIGN_LIST:-}" --run_name "$RUN_NAME"
      --expect_counts "$EXPECT_COUNTS_DAWF")
RUN_LOG="$SAVE_DIR/run_$(date +%Y%m%d_%H%M%S).log"
rm -f "$SAVE_DIR"/run_status*.json
if [[ "$DEVICE" == cuda && "$NGPU" -gt 1 ]]; then
    # shellcheck disable=SC2086
    $PY -m torch.distributed.run --standalone --nproc_per_node "$NGPU" -m mt_dawf.train "${ARGS[@]}" \
        "${TRIAL_ARGS[@]}" $EXTRA 2>&1 | tee -a "$RUN_LOG"
else
    # shellcheck disable=SC2086
    $PY -m mt_dawf.train "${ARGS[@]}" "${TRIAL_ARGS[@]}" $EXTRA 2>&1 | tee -a "$RUN_LOG"
fi
PROC_RC=${PIPESTATUS[0]}
if [[ -f "$SAVE_DIR/run_status.json" ]]; then
    # worst code over rank 0 and any other rank that failed (4 > 2 > 1 > 3 > 0)
    RC=$($PY - "$SAVE_DIR" <<'PYEOF'
import glob, json, os, sys
codes = [json.load(open(p))['code'] for p in glob.glob(os.path.join(sys.argv[1], 'run_status*.json'))]
rank = {4: 5, 2: 4, 1: 3, 3: 2, 0: 1}
print(max(codes, key=lambda c: rank.get(c, 6)))
PYEOF
)
else
    RC=1
    log "no run_status.json (process exit code $PROC_RC): the training process crashed (log: $RUN_LOG)"
fi
if [[ "$RC" == 4 && ! -f "$SAVE_DIR/STOPPED_spec9.json" && "$TRIAL" == 0 ]]; then
    cp "$(ls "$SAVE_DIR"/run_status_rank*.json 2>/dev/null | head -n 1)" "$SAVE_DIR/STOPPED_spec9.json" 2>/dev/null || true
fi
case $RC in
    0) log "OK: $SAVE_DIR" ;;
    3) log "stopped for resume at iter $($PY -c "import json,sys; print(json.load(open(sys.argv[1])).get('iter'))" "$SAVE_DIR/progress.json" 2>/dev/null)" ;;
    4) log "STOP RULE: see $SAVE_DIR/run_status.json - stop and report to Huan" ;;
    *) log "failed with code $RC (log: $RUN_LOG)" ;;
esac
exit "$RC"
