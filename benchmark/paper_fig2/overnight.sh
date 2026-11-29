#!/bin/bash
# Overnight driver for the Figure 2 benchmark.
#
# Generation is resumable, so the supervisor simply re-enters run_fig2.py until
# every cell is complete: a job that dies from an OOM or a transient CUDA fault
# is retried on the next pass instead of taking the whole night down with it.
# AF3 validation runs after each generation pass, so partial results are
# scoreable before the run finishes.
#
#   bash benchmark/paper_fig2/overnight.sh
#   tail -f /ssd/yehlin/fig2_benchmark/overnight.log

set -u
cd "$(dirname "$0")/../.." || exit 1

export CUDA_DEVICE_ORDER=PCI_BUS_ID        # GPU 3 is a T1000 8GB; never let it pass for an A100
OUT="${FIG2_OUT:-/ssd/yehlin/fig2_benchmark}"
GEN_GPUS="${GEN_GPUS:-0,1,2,4}"        # generation (GPU 3 is the T1000: never used)
VAL_GPU="${VAL_GPU:-0}"                    # AF3 validation
PANELS="${PANELS:-2F,2C,2A}"
GENERATORS="${GENERATORS:-boltz,of3,protenix,af3,chai}"
PX="${PX:-100,70}"
MAX_PASSES="${MAX_PASSES:-6}"
ND="${ND:-2F=10,2C=4,2A=3}"     # per-panel design counts; 2F=40 is the paper protocol

mkdir -p "$OUT"
LOG="$OUT/overnight.log"

# Single instance only. Concurrent drivers enumerate the same job list and race
# each other into the same output directories, which is how an earlier run ended
# up with four supervisors fighting and no structures written.
exec 9>"$OUT/.overnight.lock"
if ! flock -n 9; then
    echo "Another overnight run already holds $OUT/.overnight.lock -- exiting." >&2
    exit 1
fi
echo $$ >&9

exec > >(stdbuf -oL tee -a "$LOG") 2>&1   # line-buffered: an overnight log you can tail

echo "=============================================================="
echo " Figure 2 overnight run   $(date)"
echo "   panels=$PANELS  generators=$GENERATORS  percent_X=$PX"
echo "   generation on GPU $GEN_GPUS   AF3 validation on GPU $VAL_GPU"
echo "=============================================================="

for pass in $(seq 1 "$MAX_PASSES"); do
    echo ""
    echo "---------- generation pass $pass/$MAX_PASSES   $(date +%H:%M) ----------"
    python3 -u benchmark/paper_fig2/run_fig2.py \
        --panels "$PANELS" --generators "$GENERATORS" \
        --percent-x "$PX" --gpus "$GEN_GPUS" --num-designs "$ND"
    rc=$?

    echo ""
    echo "---------- AF3 validation after pass $pass   $(date +%H:%M) ----------"
    # validate_loop.sh may already be sweeping continuously; it holds the same
    # lock, and two AF3 processes on one card is how the generation workers got
    # OOM-killed. Skip rather than pile on.
    flock -n "$OUT/.validate.lock" \
        python3 -u benchmark/paper_fig2/validate_af3.py \
            --panels "$PANELS" --generators "$GENERATORS" \
            --percent-x "$PX" --gpu "$VAL_GPU" \
        || echo "  validation loop already running; skipping this pass's sweep"

    # run_fig2 exits having found nothing left to do once every cell is complete
    remaining=$(python3 -u benchmark/paper_fig2/run_fig2.py \
        --panels "$PANELS" --generators "$GENERATORS" --percent-x "$PX" \
        --status 2>/dev/null | grep -cE ' [0-9]+/[0-9]+$' || true)
    done_cells=$(python3 -u benchmark/paper_fig2/run_fig2.py \
        --panels "$PANELS" --generators "$GENERATORS" --percent-x "$PX" \
        --dry-run 2>/dev/null | grep -oE '[0-9]+ to run' | head -1 | grep -oE '^[0-9]+' || echo 0)
    echo "  pass $pass finished (rc=$rc); $done_cells cells still incomplete"
    [ "${done_cells:-0}" -eq 0 ] && { echo "All cells complete."; break; }
done

echo ""
echo "---------- final summary   $(date) ----------"
python3 -u benchmark/paper_fig2/run_fig2.py --panels "$PANELS" \
    --generators "$GENERATORS" --percent-x "$PX" --num-designs "$ND" --status
echo ""
echo "Results: $OUT/_af3_validation/fig2_af3_all.csv"
