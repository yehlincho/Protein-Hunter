#!/bin/bash
# One-glance progress for the Figure 2 benchmark.
OUT="${FIG2_OUT:-/ssd/yehlin/fig2_benchmark}"
echo "== $(date +%H:%M) =="
for panel in 2F 2C 2A; do
    n=$(find "$OUT/$panel" -name '*cycle_*.pdb' 2>/dev/null | wc -l)
    [ "$n" -gt 0 ] && echo "  $panel: $n structures"
done
echo "  running: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l) GPU procs"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader | sed 's/^/    gpu /'
echo "  validated: $(tail -n +2 "$OUT/_af3_validation/fig2_af3_all.csv" 2>/dev/null | wc -l) designs"
