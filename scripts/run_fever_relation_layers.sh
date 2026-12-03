#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-/data/yangjun/.conda/envs/llama/bin/python}"
RUN_DIR="${RUN_DIR:-outputs/fever_relation_layers}"
GPU_IDS="${GPU_IDS:-2,3,4,5,6,7}"
BATCH_SIZE="${BATCH_SIZE:-4}"
MODEL_PATH="${MODEL_PATH:-/data/yangjun/.cache/huggingface/models--Qwen--Qwen2.5-7B-Instruct/snapshots/bb46c15ee4bb56c5b63245ef50fd7637234d6f75}"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

IFS=',' read -r -a gpus <<< "$GPU_IDS"
if (( ${#gpus[@]} == 0 )); then
  echo "GPU_IDS must contain at least one GPU" >&2
  exit 1
fi
mkdir -p "$RUN_DIR/logs"
if [[ ! -f "$RUN_DIR/manifest.json" ]]; then
  "$PYTHON_BIN" -m crestfc.fever_relation_layers prepare \
    --run-dir "$RUN_DIR" --model "$MODEL_PATH" --n-shards "${#gpus[@]}"
fi

pids=()
for shard in "${!gpus[@]}"; do
  gpu="${gpus[$shard]}"
  CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON_BIN" -m crestfc.fever_relation_layers extract \
    --run-dir "$RUN_DIR" --shard "$shard" --batch-size "$BATCH_SIZE" \
    > "$RUN_DIR/logs/shard${shard}.log" 2>&1 &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
  wait "$pid" || failed=1
done
if (( failed )); then
  echo "At least one extraction shard failed; inspect $RUN_DIR/logs/" >&2
  exit 1
fi

CUDA_VISIBLE_DEVICES="${gpus[0]}" "$PYTHON_BIN" -m crestfc.fever_relation_layers fit \
  --run-dir "$RUN_DIR" --probe-device cuda:0
