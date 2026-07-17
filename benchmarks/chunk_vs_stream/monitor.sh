#!/usr/bin/env bash
# Per-run side measurements: PCIe H2D/D2H throughput (dmon) + MoE-Infinity
# engine metrics. Usage: monitor.sh <mode> <tag> <outdir> <port>
# (killed by the driver when bench ends). Mirrors exp1's monitor.sh.
mode=$1 tag=$2 outdir=$3 port=$4

nvidia-smi dmon -i 0 -s ut -d 1 -o DT -f "$outdir/dmon_${mode}_${tag}.csv" &
DMON_PID=$!
trap 'kill $DMON_PID 2>/dev/null' EXIT

while sleep 5; do
  metrics=$(env -u LD_LIBRARY_PATH curl -s "localhost:$port/metrics" \
    | grep -E '^moe_' | tr '\n' ' ')
  echo "$(date +%s) $metrics" >> "$outdir/prom_${mode}_${tag}.log"
done
