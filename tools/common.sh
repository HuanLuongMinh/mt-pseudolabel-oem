#!/bin/bash
# Shared setup of run_baseline.sh and tools/run.sh (sourced, not executed).
#   mt_setup  -> environment report, restore of the previous Kaggle session, pretrained check, split, cities.
# Sets: NGPU PTH PART_DIR SPLIT_TAG FOUND_ROOT CITIES_JSON
# Origin: steps 2-5 follow Huan's own run_baseline.sh in CCVC_Demo (b44dc57); rewritten for mt_oem_arbiter.

die() { echo "[mt] ERROR: $*" >&2; exit 2; }
log() { echo "[mt] $*"; }

mt_defaults() {
    export PYTHONIOENCODING=utf-8          # Δ / Vietnamese text in the logs on any console
    PY=${PYTHON:-python}
    DEVICE=${DEVICE:-cuda}
    SEARCH_ROOT=${SEARCH_ROOT:-/kaggle/input}
    OUT_ROOT=${OUT_ROOT:-/kaggle/working/exp/oem_mt}
    PART_ROOT=${PART_ROOT:-/kaggle/working/partitions/oem}
    RESTORE_DIR=${RESTORE_DIR:-auto}
    DATA_ROOT=${DATA_ROOT:-}
    PRETRAINED_DIR=${PRETRAINED_DIR:-}
    SPLIT_SEED=${SPLIT_SEED:-0}
    # CCVC split on the current Kaggle mirror (spec 1.1); empty string disables the check (tests only)
    EXPECT_COUNTS=${EXPECT_COUNTS-1_8=287/2016,1_4=575/1728,val=384}
}

mt_setup() {
    local split=$1
    for mod in tifffile matplotlib yaml; do
        $PY -c "import $mod" 2>/dev/null || { pkg=$mod; [[ $mod == yaml ]] && pkg=pyyaml; log "installing $pkg"; $PY -m pip install -q "$pkg" || die "pip install $pkg failed"; }
    done
    if [[ "$DEVICE" == cuda ]]; then
        $PY -c "import fvcore" 2>/dev/null || { log "installing fvcore (GMACs in TRIAL; optional)"; $PY -m pip install -q fvcore || log "fvcore could not be installed: GMACs will be null"; }
    fi
    $PY tools/check_env.py --search_root "$SEARCH_ROOT" --work_dir "$(dirname "$(dirname "$OUT_ROOT")")"
    if [[ "$DEVICE" == cuda ]]; then
        NGPU=$($PY tools/check_env.py --gpu_count) || die "PyTorch not importable"
        [[ "$NGPU" -ge 1 ]] || die "no GPU visible (Kaggle: Accelerator = GPU T4 x2)"
    else
        NGPU=1
    fi

    # previous session's output (exp/ + partitions/)
    $PY tools/restore_output.py --restore_dir "$RESTORE_DIR" --search_root "$SEARCH_ROOT" \
        --out_root "$OUT_ROOT" --part_root "$PART_ROOT" || die "restore failed (see above)"

    # pretrained deep-stem ResNet-101 (UniMatch README link; Kaggle dataset model_lab / model-lab)
    if [[ -n "$PRETRAINED_DIR" ]]; then
        PTH=$(find "$PRETRAINED_DIR" -name resnet101.pth 2>/dev/null | sort | head -n 1)
    else
        local all
        all=$(find "$SEARCH_ROOT" -maxdepth 6 -name resnet101.pth 2>/dev/null | sort)
        PTH=$(grep -E 'model[-_]lab' <<< "$all" | head -n 1)
        [[ -n "$PTH" ]] || PTH=$(head -n 1 <<< "$all")
    fi
    [[ -n "$PTH" && -f "$PTH" ]] || die "resnet101.pth not found (${PRETRAINED_DIR:-under $SEARCH_ROOT}); add the Kaggle dataset model_lab or set PRETRAINED_DIR"
    $PY tools/check_pretrained.py --path "$PTH" --arch resnet101 || die "pretrained weights rejected (< 95% keys, spec 9)"

    # data check + split (CCVC prepare_oem.py, SPLIT_SEED 0) + md5
    local prep_log
    prep_log=$(mktemp)
    $PY tools/prepare_oem.py --split "$split" --split_seed "$SPLIT_SEED" ${DATA_ROOT:+--data_root "$DATA_ROOT"} \
        --search_root "$SEARCH_ROOT" --part_root "$PART_ROOT" --expect "$EXPECT_COUNTS" | tee "$prep_log"
    [[ ${PIPESTATUS[0]} -eq 0 ]] || { rm -f "$prep_log"; die "data check / split failed (see above; spec 9: stop and ask)"; }
    PART_DIR=$(grep '^PART_DIR=' "$prep_log" | tail -n 1 | cut -d= -f2-)
    rm -f "$prep_log"
    [[ -d "$PART_DIR" ]] || die "split directory not created"
    SPLIT_TAG=$(basename "$PART_DIR")
    FOUND_ROOT=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['data_root'])" "$PART_DIR/split_info.json")

    # cities seen / unseen (spec 1.2)
    CITIES_JSON="$PART_DIR/cities_${split}.json"
    $PY -m mt_oem.data.cities --part_dir "$PART_DIR" --val_list "$PART_ROOT/val.txt" --out "$CITIES_JSON" \
        || die "cannot extract the cities from the file names (spec 1.2 / 9: stop and report)"
}

mt_run_dir() {   # <oracle> -> run directory (spec 6)
    echo "$OUT_ROOT/$SPLIT_TAG/mt_$1/it$ITERS/seed$SEED"
}
