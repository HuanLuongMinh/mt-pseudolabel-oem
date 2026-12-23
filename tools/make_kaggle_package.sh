#!/bin/bash
# Build mt_oem.zip (code only: no data, no .pth) from the committed HEAD, for upload as a Kaggle dataset.
#   bash tools/make_kaggle_package.sh [out.zip]
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${1:-mt_oem.zip}
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
    echo "[package] WARNING: uncommitted changes are NOT in the zip (it is built from HEAD $(git rev-parse --short HEAD))"
fi
# CODE_COMMIT inside the zip: config.json records it on Kaggle, where the unzipped code has no .git
git archive --format=zip --prefix=mt_oem_arbiter/ --add-virtual-file="mt_oem_arbiter/CODE_COMMIT:$(git rev-parse HEAD)" \
    -o "$OUT" HEAD
echo "[package] $OUT from commit $(git rev-parse HEAD) ($(du -h "$OUT" | cut -f1))"
