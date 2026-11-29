#!/bin/bash
# Periodic AF3 validation, run alongside generation.
#
# overnight.sh only validates between generation passes, but pass 1 of the full
# matrix takes ~14 h -- so without this loop there would be no scored results,
# and no figure, until the whole sweep finished. Cells are cached once scored,
# so each sweep only pays for cells that finished since the last one.
#
#   bash benchmark/paper_fig2/validate_loop.sh
#   tail -f /ssd/yehlin/fig2_benchmark/validate_loop.log

set -u
cd "$(dirname "$0")/../.." || exit 1

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # shares a GPU with generation
# AF3 is JAX, which preallocates ~75% of the card by default: left alone it took
# 54 GB and OOM-killed the generation job sharing that GPU. Cap it so validation
# and one design job coexist (~28 GB + ~20 GB on an 80 GB A100).
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=.35
OUT="${FIG2_OUT:-/ssd/yehlin/fig2_benchmark}"
VAL_GPU="${VAL_GPU:-0}"
PANELS="${PANELS:-2F,2A,2C}"
GENERATORS="${GENERATORS:-boltz,of3,protenix,af3,chai}"
PX="${PX:-100,70}"
EVERY="${EVERY:-3000}"      # ~50 min between sweeps

mkdir -p "$OUT"
LOG="$OUT/validate_loop.log"

exec 8>"$OUT/.validate.lock"
if ! flock -n 8; then
    echo "Another validation loop already holds $OUT/.validate.lock -- exiting." >&2
    exit 1
fi
echo $$ >&8

exec > >(stdbuf -oL tee -a "$LOG") 2>&1

echo "=== validation loop started $(date)  gpu=$VAL_GPU  every ${EVERY}s ==="
while true; do
    echo ""
    echo "---------- validation sweep $(date +%H:%M) ----------"
    python3 -u benchmark/paper_fig2/validate_af3.py \
        --panels "$PANELS" --generators "$GENERATORS" \
        --percent-x "$PX" --gpu "$VAL_GPU"
    echo "  sweep done $(date +%H:%M); sleeping ${EVERY}s"
    sleep "$EVERY"
done
