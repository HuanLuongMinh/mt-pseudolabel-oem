#!/bin/bash
# ONE mean-teacher run (spec 6). Normally called by ../run_baseline.sh; can also be used alone:
#   SPLIT=1_8 ORACLE=none bash tools/run.sh
#   SPLIT=1_8 TRIAL=1 bash tools/run.sh
# Exit code: 0 finished / trial done / already finished, 3 stopped for resume (run the same command again),
#            4 stop rule of spec 9 (NaN, collapse, OOM), 2 configuration / data problem, 1 other error.

# ===== CẤU HÌNH (spec 6) — đổi bằng biến môi trường, không cần sửa file =====
SPLIT=${SPLIT-}                      # 1_8 | 1_4 — một split mỗi lần
ORACLE=${ORACLE:-none}               # none | o1 | o2 | o3 (hoặc tên weight_fn đã đăng ký)
TRIAL=${TRIAL:-0}                    # 1 = chạy thử TRIAL_ITERS rồi eval một lần (+ model_cost.json)
TRIAL_ITERS=${TRIAL_ITERS:-300}
ITERS=${ITERS:-20000}                # chốt T = 20k (08/12)
EVAL_EVERY_ITERS=${EVAL_EVERY_ITERS:-2000}
SEED=${SEED:-0}
SPLIT_SEED=${SPLIT_SEED:-0}
TAU=${TAU:-0.95}
EMA=${EMA:-0.99}
LAMBDA_U=${LAMBDA_U:-1.0}
DATA_ROOT=${DATA_ROOT:-}; PRETRAINED_DIR=${PRETRAINED_DIR:-}
OUT_ROOT=${OUT_ROOT:-/kaggle/working/exp/oem_mt}
FORCE=${FORCE:-0}                    # 1 = chạy lại run đã xong (thư mục cũ được đổi tên, không xóa)
# ----- hệ thống (thường không đổi) -----
BATCH_SIZE=${BATCH_SIZE:-2}          # mỗi GPU, mỗi loader (spec 3: 2 + 2 / GPU)
CROP_SIZE=${CROP_SIZE:-512}
NUM_WORKERS=${NUM_WORKERS:-2}
CKPT_EVERY_ITERS=${CKPT_EVERY_ITERS:-500}
MAX_OUTPUT_GB=${MAX_OUTPUT_GB:-18}   # Kaggle keeps <= 20 GB of /kaggle/working: prune teacher_<iter>.pth above this
MAX_SESSION_HOURS=${MAX_SESSION_HOURS:-11.0}
SAFETY_MIN=${SAFETY_MIN:-20}
SESSION_START=${SESSION_START:-$(date +%s)}
LOG_EVERY=${LOG_EVERY:-50}
COLLAPSE_FRAC=${COLLAPSE_FRAC:-0.9}
COST_SIZES=${COST_SIZES:-512,1024}
STOP_AFTER_ITERS=${STOP_AFTER_ITERS:-0}   # tests only
SKIP_SETUP=${SKIP_SETUP:-0}               # 1 = run_baseline.sh already did restore/split/cities
EXTRA=${EXTRA:-}
# =============================================================================

set -uo pipefail
cd "$(dirname "$0")/.." || exit 2
source tools/common.sh
mt_defaults

[[ -n "$SPLIT" ]] || die "SPLIT is empty (1_8 | 1_4)"
[[ "$SPLIT" =~ [[:space:],\;] ]] && die "SPLIT='$SPLIT' holds several values: exactly ONE split per call"
SPLIT=${SPLIT//\//_}
[[ "$SPLIT" =~ ^(1_16|1_8|1_4|1_2|n[0-9]+)$ ]] || die "invalid SPLIT '$SPLIT'"
$PY -c "import sys; from mt_oem.weighting import available; sys.exit(0 if sys.argv[1] in available() else 1)" "$ORACLE" \
    || die "ORACLE '$ORACLE' is not a registered weight_fn ($($PY -c 'from mt_oem.weighting import available; print(", ".join(available()))'))"
[[ "$TRIAL" =~ ^[01]$ ]] || die "TRIAL must be 0 or 1"
[[ "$FORCE" =~ ^[01]$ ]] || die "FORCE must be 0 or 1"

if [[ "$SKIP_SETUP" == 1 ]]; then
    : "${PART_DIR:?}" "${PTH:?}" "${FOUND_ROOT:?}" "${CITIES_JSON:?}" "${NGPU:?}"
    SPLIT_TAG=$(basename "$PART_DIR")
else
    mt_setup "$SPLIT"
fi

RUN_DIR=$(mt_run_dir "$ORACLE")
SAVE_DIR=$RUN_DIR
TRIAL_ARGS=""
if [[ "$TRIAL" == 1 ]]; then
    SAVE_DIR="$RUN_DIR/trial"
    rm -rf "$SAVE_DIR"
    TRIAL_ARGS="--trial_iters $TRIAL_ITERS"
else
    DONE=0; STOPPED=0
    [[ -f "$RUN_DIR/final_eval.json" ]] && DONE=1
    [[ -f "$RUN_DIR/STOPPED_spec9.json" ]] && STOPPED=1
    if [[ "$FORCE" == 1 && ( $DONE == 1 || $STOPPED == 1 ) ]]; then
        OLD="${RUN_DIR}_old_$(date +%Y%m%d_%H%M%S)"
        mv "$RUN_DIR" "$OLD" || die "cannot rename $RUN_DIR"
        log "FORCE=1: previous run directory renamed (not deleted) -> $OLD"
    elif [[ "$FORCE" == 1 && -d "$RUN_DIR" ]]; then
        # FORCE only restarts a FINISHED or STOPPED run: an unfinished one resumes (so re-running the same
        # command with --force in the next session does not throw away the progress of this session)
        log "FORCE=1 ignored: $RUN_DIR is unfinished -> it resumes. To restart it, rename/delete it by hand."
    elif [[ $DONE == 1 ]]; then
        log "run đã xong, bỏ qua: $RUN_DIR/final_eval.json (FORCE=1 để chạy lại)"
        exit 0
    elif [[ $STOPPED == 1 ]]; then
        log "run đã DỪNG theo quy tắc spec 9: $(cat "$RUN_DIR/STOPPED_spec9.json")"
        log "không tự chạy tiếp. Báo Huan; chỉ chạy lại với FORCE=1 (thư mục cũ được giữ, đổi tên)."
        exit 4
    fi
fi
mkdir -p "$SAVE_DIR"
cp "$CITIES_JSON" "$SAVE_DIR/" 2>/dev/null || true

NL=$(grep -c . "$PART_DIR/labeled.txt"); NU=$(grep -c . "$PART_DIR/unlabeled.txt"); NV=$(grep -c . "$PART_ROOT/val.txt")
log "================================================================"
log "split $SPLIT | ORACLE $ORACLE | ITERS $ITERS | seed $SEED | split_seed $SPLIT_SEED | GPUs $NGPU"
log "images: labeled $NL | unlabeled $NU | val $NV"
log "results -> $SAVE_DIR   (free disk $(df -h "$OUT_ROOT" 2>/dev/null | awk 'NR==2{print $4}'))"
[[ "$TRIAL" == 1 ]] && log "TRIAL: $TRIAL_ITERS iterations + 1 evaluation + model_cost.json"
log "================================================================"

ARGS=(--config configs/oem.yaml --data_root "$FOUND_ROOT"
      --labeled_list "$PART_DIR/labeled.txt" --unlabeled_list "$PART_DIR/unlabeled.txt"
      --val_list "$PART_ROOT/val.txt" --split_info "$PART_DIR/split_info.json" --cities_json "$CITIES_JSON"
      --save_path "$SAVE_DIR" --split "$SPLIT" --split_seed "$SPLIT_SEED" --oracle "$ORACLE"
      --iters "$ITERS" --eval_every "$EVAL_EVERY_ITERS" --ckpt_every "$CKPT_EVERY_ITERS" --seed "$SEED"
      --tau "$TAU" --ema "$EMA" --lambda_u "$LAMBDA_U" --batch_size "$BATCH_SIZE" --crop_size "$CROP_SIZE"
      --num_workers "$NUM_WORKERS" --device "$DEVICE" --pretrained "$PTH"
      --max_session_hours "$MAX_SESSION_HOURS" --safety_min "$SAFETY_MIN" --session_start "$SESSION_START"
      --log_every "$LOG_EVERY" --collapse_frac "$COLLAPSE_FRAC" --cost_sizes "$COST_SIZES"
      --stop_after_iters "$STOP_AFTER_ITERS"
      --output_root "$(dirname "$(dirname "$OUT_ROOT")")" --max_output_gb "$MAX_OUTPUT_GB")
RUN_LOG="$SAVE_DIR/run_$(date +%Y%m%d_%H%M%S).log"
rm -f "$SAVE_DIR"/run_status*.json
if [[ "$DEVICE" == cuda && "$NGPU" -gt 1 ]]; then
    # shellcheck disable=SC2086
    $PY -m torch.distributed.run --standalone --nproc_per_node "$NGPU" -m mt_oem.engine.train "${ARGS[@]}" \
        $TRIAL_ARGS $EXTRA 2>&1 | tee -a "$RUN_LOG"
else
    # shellcheck disable=SC2086
    $PY -m mt_oem.engine.train "${ARGS[@]}" $TRIAL_ARGS $EXTRA 2>&1 | tee -a "$RUN_LOG"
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
    3) log "stopped for resume: save /kaggle/working (Save Version), attach it next session and run the SAME command" ;;
    4) log "STOP RULE (spec 9): see $SAVE_DIR/run_status.json - stop and report to Huan" ;;
    *) log "failed with code $RC (log: $RUN_LOG)" ;;
esac
exit "$RC"
