#!/usr/bin/env bash
# Chunked vs phase-exclusive vs plain continuous-batching prefill scheduling
# under MoE-Infinity expert prefetching — experiment driver. Mirrors the
# vllm-MoE exp1 driver (chunked_v_non_chunked/run_matrix.sh).
#
# Usage:
#   ./run_matrix.sh smoke                 # 20 reqs @ 0.05 QPS on "plain"
#   ./run_matrix.sh probe [mode...]       # capacity probe (rate=inf) per mode
#   ./run_matrix.sh matrix [mode...]      # full QPS sweep (QPS_GRID env, default computed per mode)
#
# Per-mode QPS override (set after probes if a mode saturates below the grid):
#   QPS_GRID_chunked="0.05 0.1 0.15" ./run_matrix.sh matrix chunked
set -uo pipefail

MOE_ENV=/export3/obasit/ClusterMoE/envs/moe-inf/bin
VLLM_ENV=/home/obasit/miniconda3/envs/vllm-moe/bin
EXP=/export3/obasit/ClusterMoE/experiments/exp2_moe_infinity
DATASET=/export3/obasit/ClusterMoE/experiments/exp1_chunk_interference/dataset/wildchat_1k.jsonl
SCRIPTDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL=Qwen/Qwen3-Coder-30B-A3B-Instruct
PORT=8000

export HF_HOME=/export3/obasit/hf_home
export CUDA_VISIBLE_DEVICES=0
# Root disk is tight; FlashInfer's JIT kernel cache can grow to several GB.
export FLASHINFER_WORKSPACE_BASE=/export3/obasit/ClusterMoE/flashinfer_workspace

# System curl breaks under the conda LD_LIBRARY_PATH (libffi symbol clash)
CURL="env -u LD_LIBRARY_PATH curl"

# Both A40s sit on NUMA node 1 (nvidia-smi topo -m: CPUs 8-15,24-31). Bind all
# server processes there; memory follows via first-touch (--localalloc).
NUMACTL="$MOE_ENV/numactl --cpunodebind=1 --localalloc"

# The original plan values (0.65/0.15) still OOM under live serving even
# after fixing two real bugs that were eating headroom: (1) the KV cache had
# no per-layer dimension, so all decoder layers silently shared one cache
# slot and it was ~48x under-allocated relative to its nominal budget — a
# correctness bug, not just a sizing one; (2) PagedAttentionBackend always
# allocated BOTH the custom-kernel k_cache/v_cache AND FlashInfer's
# _fi_kv_cache, even though the former is dead weight once FlashInfer is
# active (written, never read) — doubling real KV memory use. Both are
# fixed. 0.55/0.08 was then found to be too SMALL in the other direction:
# Qwen3-Coder-30B-A3B has 128 experts x 48 layers = 6144 total expert slots
# (~9MB each, bf16, hidden=2048/intermediate=768) — 0.55 only caches ~1200-1270
# of them (~20%), causing pathological LRU thrashing ("All cached expert
# locked, waiting for cache to be available") that inflated single-request
# latency to 15-20+ minutes. 0.60 verified (2026-07-18, quick greedy +
# ignore_eos health check) to eliminate the thrashing entirely — zero lock
# warnings, zero FreeMemory errors, GPU settled at ~34.8/46 GiB, both
# requests completed in well under a minute combined. Retune only with a
# fresh OOM check under real multi-request traffic, not just this 2-request
# probe.
COMMON="--model $MODEL --offload-dir /export3/obasit/ClusterMoE/moe_infinity_offload \
  --device-memory-ratio 0.60 --kv-cache-memory-ratio 0.08 --host-memory-ratio 0.9 \
  --prefetch --speculative-prefetch --num-threads 4 \
  --max-batch-size 16 --port $PORT"
# --speculative-prefetch-overlap dropped: smoke test hit its documented cache-
# pressure failure mode ("All cached expert locked, waiting for cache to be
# available") within ~1 min of steady traffic, driving TTFT to 15+ min/req.
# Applied to all modes equally per the plan's contingency.
CHUNKED="--scheduling-mode chunked --prefill-chunk-size 1024 --max-tokens-per-step 1024"
PHASE_EXCLUSIVE="--scheduling-mode phase_exclusive --max-tokens-per-step 8192"
PLAIN="--scheduling-mode plain --max-tokens-per-step 8192"

declare -A SERVER_ARGS=(
  [plain]="$COMMON $PLAIN"
  [chunked]="$COMMON $CHUNKED"
  [phase_exclusive]="$COMMON $PHASE_EXCLUSIVE"
)
ALL_MODES="plain chunked phase_exclusive"

SERVER_PID=""

start_server() {  # $1=mode $2=stage
  local mode=$1 stage=$2
  echo "[$(date +%T)] starting server: $mode"
  # shellcheck disable=SC2086
  $NUMACTL $MOE_ENV/python -m moe_infinity.entrypoints.openai.api_server_v2 \
    ${SERVER_ARGS[$mode]} \
    > "$EXP/logs/server_${mode}_${stage}.log" 2>&1 &
  SERVER_PID=$!
}

wait_ready() {  # up to 60 min (first start converts the offload store)
  for _ in $(seq 1 360); do
    $CURL -sf "localhost:$PORT/health" > /dev/null && return 0
    kill -0 "$SERVER_PID" 2> /dev/null || { echo "server died (see log)"; return 1; }
    sleep 10
  done
  echo "server readiness timeout"; return 1
}

start_server_ready() {  # $1=mode $2=stage — retry belt-and-braces (see exp1)
  local mode=$1 stage=$2
  for attempt in 1 2 3; do
    start_server "$mode" "$stage"
    wait_ready && return 0
    echo "[$(date +%T)] startup attempt $attempt failed for $mode, retrying"
    stop_server
  done
  echo "[$(date +%T)] giving up on $mode after 3 attempts"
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

run_bench() {  # $1=mode $2=tag $3=num_prompts $4...=extra bench args
  local mode=$1 tag=$2 nprompts=$3; shift 3
  bash "$SCRIPTDIR/monitor.sh" "$mode" "$tag" "$EXP/monitor" "$PORT" &
  local mon_pid=$!
  # Client-only LD_LIBRARY_PATH: the vllm-moe env's zmq needs its own libstdc++,
  # but must not leak into the moe-inf server process (different conda env).
  LD_LIBRARY_PATH="$VLLM_ENV/../lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  $NUMACTL $VLLM_ENV/vllm bench serve \
    --backend openai --host 127.0.0.1 --port $PORT --model $MODEL \
    --dataset-name custom --dataset-path "$DATASET" \
    --custom-output-len -1 --num-prompts "$nprompts" --seed 0 --disable-shuffle \
    --ignore-eos --num-warmups 3 --burstiness 1.0 \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 \
    --save-result --save-detailed --result-dir "$EXP/results" \
    --result-filename "${mode}_${tag}.json" \
    "$@" >> "$EXP/logs/bench_${mode}_${tag}.log" 2>&1
  local rc=$?
  kill "$mon_pid" 2> /dev/null; pkill -P "$mon_pid" 2> /dev/null
  echo "[$(date +%T)] bench $mode/$tag done (rc=$rc)"
}

check_server_health() {  # $1=mode $2=stage — fail loudly if key features silently inactive
  local log="$EXP/logs/server_${1}_${2}.log"
  grep -m1 "Paged attention backend constructed" "$log" || echo "WARNING: no paged-attention activation line in $log"
  grep -m1 "flashinfer=True" "$log" || echo "WARNING: FlashInfer not active (or backend line missing) in $log"
  grep -m1 -i "Failed to construct PagedAttentionBackend" "$log" && echo "WARNING: paged attention backend construction failed, see traceback in $log"
  grep -m1 -i "All cached expert locked" "$log" && echo "WARNING: cache-pressure IBP failure mode seen in $log"
  true
}

check_numa_placement() {  # verify server memory actually sits on node 1
  local pid
  pid=$(pgrep -f "api_server_v2" | head -1)
  [ -z "$pid" ] && { echo "WARNING: no server pid for NUMA check"; return; }
  awk '{for(i=1;i<=NF;i++){if($i~/^N0=/){split($i,a,"=");n0+=a[2]} if($i~/^N1=/){split($i,b,"=");n1+=b[2]}}}
       END {printf "NUMA placement: node0 %.1f GiB, node1 %.1f GiB\n", n0*4096/2^30, n1*4096/2^30}' \
    "/proc/$pid/numa_maps" 2>/dev/null
}

cmd=${1:-matrix}; shift || true
modes=${*:-$ALL_MODES}

case $cmd in
  smoke)
    start_server_ready plain smoke || exit 1
    check_server_health plain smoke; check_numa_placement
    run_bench plain smoke 20 --request-rate 0.05 --metadata mode=plain stage=smoke
    stop_server
    ;;
  probe)
    for mode in $modes; do
      start_server_ready "$mode" probe || continue
      check_server_health "$mode" probe; check_numa_placement
      run_bench "$mode" probe 100 --request-rate inf --max-concurrency 16 \
        --metadata "mode=$mode" stage=probe
      stop_server
    done
    ;;
  matrix)
    for mode in $modes; do
      grid_var="QPS_GRID_${mode}"
      grid="${!grid_var:-${QPS_GRID:-0.1 0.2 0.3}}"
      start_server_ready "$mode" matrix || continue
      check_server_health "$mode" matrix; check_numa_placement
      for qps in $grid; do
        run_bench "$mode" "${qps}qps" "${NPROMPTS:-100}" --request-rate "$qps" \
          --metadata "mode=$mode" "qps=$qps"
      done
      stop_server
    done
    ;;
  *) echo "unknown command: $cmd"; exit 1 ;;
esac
echo "[$(date +%T)] all done: $cmd"
