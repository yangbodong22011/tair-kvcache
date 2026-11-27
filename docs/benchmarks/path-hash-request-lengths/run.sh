#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
run_id=${1:?Usage: ./run.sh RUN_ID [OPTIONS]}
shift
if [[ ! "$run_id" =~ ^[a-zA-Z0-9-]+$ ]]; then
    printf '%s\n' 'Use an ASCII run ID with letters, digits or hyphens.' >&2
    exit 2
fi
export PYTHONDONTWRITEBYTECODE=1
kvcm_parent=${KVCM_LAB_PARENT:-/root/agent-tasks}
kvcm_python=${KVCM_BENCH_PYTHON:-"$kvcm_parent/sglang-kvcm-baseline/venv/bin/python"}
mkdir -p logs
nvidia-smi --query-gpu=timestamp,index,name,memory.used,utilization.gpu,temperature.gpu,power.draw,clocks.sm \
    --format=csv --loop=5 > "logs/$run_id-gpu.csv" &
gpu_sampler=$!
trap 'kill "$gpu_sampler" 2>/dev/null || true' EXIT
"$kvcm_python" -u bench.py "$run_id" "$@" 2>&1 | tee "logs/$run_id.log"
