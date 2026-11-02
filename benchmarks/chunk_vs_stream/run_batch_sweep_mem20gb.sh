#!/usr/bin/env bash
# MoE-Infinity, no-prefetch, plain scheduling, batch-size sweep -- GPU memory
# capped to ~20 GiB (rest of the model lives on CPU). Mirrors
# run_batch_sweep.sh but with --device-memory-ratio/--kv-cache-memory-ratio
# scaled down from the full-memory 0.60/0.08 to hit the tighter budget.
#
# Verified via live smoke test (2026-07-20): 0.32/0.04 gave num_gpu_blocks=1213
# (half of the 0.60/0.08 config's 2426, proportional as expected) and, after
# driving a few real requests (MoE-Infinity's expert cache fills lazily under
# load rather than pre-allocating like vLLM), steady-state nvidia-smi usage
# settled at 21075 MiB (~20.58 GiB) -- in the same band as the vLLM UVA
# (20.06 GiB) and Prefetch (21.19 GiB) configs for this sweep. No cache-thrash
# ("All cached expert locked") symptoms in the 6-request smoke run.
#
# Usage:
#   ./run_batch_sweep_mem20gb.sh sweep
#   BATCH_GRID="2 8" NPROMPTS=25 ./run_batch_sweep_mem20gb.sh sweep
set -uo pipefail

MOE_ENV=/export3/obasit/ClusterMoE/envs/moe-inf/bin
VLLM_ENV=/home/obasit/miniconda3/envs/vllm-moe/bin
EXP=${EXP:-/export3/obasit/ClusterMoE/experiments/exp5_mem20gb/moe_infinity}
DATASET=/export3/obasit/ClusterMoE/experiments/exp1_chunk_interference/dataset/wildchat_1k.jsonl
SCRIPTDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL=Qwen/Qwen3-Coder-30B-A3B-Instruct
PORT=8000
NPROMPTS=${NPROMPTS:-25}
BATCH_GRID=${BATCH_GRID:-"2 4 8 16 24"}
mkdir -p "$EXP/results" "$EXP/logs" "$EXP/monitor"

export HF_HOME=/export3/obasit/hf_home
export CUDA_VISIBLE_DEVICES=0
export FLASHINFER_WORKSPACE_BASE=/export3/obasit/ClusterMoE/flashinfer_workspace

CURL="env -u LD_LIBRARY_PATH curl"
NUMACTL="$MOE_ENV/numactl --cpunodebind=1 --localalloc"

COMMON="--model $MODEL --offload-dir /export3/obasit/ClusterMoE/moe_infinity_offload \
  --device-memory-ratio 0.32 --kv-cache-memory-ratio 0.04 --host-memory-ratio 0.9 \
  --num-threads 4 --scheduling-mode plain --max-tokens-per-step 8192 --port $PORT"

SERVER_PID=""

start_server() {  # $1=batch $2=stage
  local batch=$1 stage=$2
  echo "[$(date +%T)] starting server: noprefetch_plain batch=$batch"
  # shellcheck disable=SC2086
  $NUMACTL $MOE_ENV/python -m moe_infinity.entrypoints.openai.api_server_v2 \
    $COMMON --max-batch-size "$batch" \
    > "$EXP/logs/server_b${batch}_${stage}.log" 2>&1 &
  SERVER_PID=$!
}

wait_ready() {
  for _ in $(seq 1 360); do
    $CURL -sf "localhost:$PORT/health" > /dev/null && return 0
    kill -0 "$SERVER_PID" 2> /dev/null || { echo "server died (see log)"; return 1; }
    sleep 10
  done
  echo "server readiness timeout"; return 1
}

start_server_ready() {  # $1=batch $2=stage
  local batch=$1 stage=$2
  for attempt in 1 2 3; do
    start_server "$batch" "$stage"
    wait_ready && return 0
    echo "[$(date +%T)] startup attempt $attempt failed for batch=$batch, retrying"
    stop_server
  done
  echo "[$(date +%T)] giving up on batch=$batch after 3 attempts"
  return 1
}

stop_server() {
  [ -n "$SERVER_PID" ] && kill "$SERVER_PID" 2> /dev/null
  wait "$SERVER_PID" 2> /dev/null
  SERVER_PID=""
  until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)" -lt 1000 ]; do
    sleep 5
  done
}

run_bench() {  # $1=batch
  local batch=$1 tag="b${batch}"
  bash "$SCRIPTDIR/monitor.sh" noprefetch_plain "$tag" "$EXP/monitor" "$PORT" &
  local mon_pid=$!
  LD_LIBRARY_PATH="$VLLM_ENV/../lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  $NUMACTL $VLLM_ENV/vllm bench serve \
    --backend openai --host 127.0.0.1 --port $PORT --model $MODEL \
    --dataset-name custom --dataset-path "$DATASET" \
    --custom-output-len -1 --num-prompts "$NPROMPTS" --seed 0 --disable-shuffle \
    --ignore-eos --num-warmups 3 --burstiness 1.0 \
    --request-rate inf --max-concurrency "$batch" \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 \
    --save-result --save-detailed --result-dir "$EXP/results" \
    --result-filename "noprefetch_plain_${tag}.json" \
    --metadata engine=moe-infinity prefetch=off scheduling=plain "max_batch_size=$batch" "gpu_mem_budget=20GB" \
    >> "$EXP/logs/bench_${tag}.log" 2>&1
  local rc=$?
  kill "$mon_pid" 2> /dev/null; pkill -P "$mon_pid" 2> /dev/null
  echo "[$(date +%T)] bench noprefetch_plain/$tag done (rc=$rc)"
}

check_server_health() {  # $1=batch $2=stage
  local log="$EXP/logs/server_b${1}_${2}.log"
  grep -m1 "Paged attention backend constructed" "$log" || echo "WARNING: no paged-attention activation line in $log"
  grep -m1 -i "All cached expert locked" "$log" && echo "WARNING: cache-pressure failure mode seen in $log"
  true
}

cmd=${1:-sweep}

case $cmd in
  sweep)
    for batch in $BATCH_GRID; do
      start_server_ready "$batch" sweep || continue
      check_server_health "$batch" sweep
      run_bench "$batch"
      stop_server
    done
    ;;
  *) echo "unknown command: $cmd"; exit 1 ;;
esac
echo "[$(date +%T)] all done: $cmd"
