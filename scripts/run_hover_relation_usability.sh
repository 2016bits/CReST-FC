#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHON_BIN="${PYTHON_BIN:-/data/yangjun/.conda/envs/llama/bin/python}"
RUN_DIR="${RUN_DIR:-outputs/hover_relation_usability}"
GPU_IDS="${GPU_IDS:-2,3,4,5,6,7}"
MODEL_PATH="${MODEL_PATH:-/data/yangjun/.cache/huggingface/models--Qwen--Qwen2.5-7B-Instruct/snapshots/bb46c15ee4bb56c5b63245ef50fd7637234d6f75}"
ENCODE_BATCH="${ENCODE_BATCH:-4}"
DECODE_BATCH="${DECODE_BATCH:-8}"
PER_LABEL="${PER_LABEL:-0}"
REUSE_FROM="${REUSE_FROM:-}"
DECODER_PROTOCOL="${DECODER_PROTOCOL:-raw}"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

IFS=',' read -r -a gpus <<< "$GPU_IDS"
if (( ${#gpus[@]} == 0 )); then
  echo "GPU_IDS must contain at least one GPU" >&2
  exit 1
fi
mkdir -p "$RUN_DIR/logs"
if [[ ! -f "$RUN_DIR/manifest.json" ]]; then
  if [[ -n "$REUSE_FROM" ]]; then
    if [[ ! -f "$REUSE_FROM/prompt_pilot_train.json" ]]; then
      CUDA_VISIBLE_DEVICES="${gpus[0]}" "$PYTHON_BIN" scripts/pilot_hover_decoder_prompts.py \
        --run-dir "$REUSE_FROM"
    fi
    "$PYTHON_BIN" -m crestfc.hover_relation_usability \
      --run-dir "$RUN_DIR" --reuse-from "$REUSE_FROM" \
      --decoder-protocol "$DECODER_PROTOCOL"
  else
    "$PYTHON_BIN" -m crestfc.hover_relation_usability \
      --run-dir "$RUN_DIR" --model "$MODEL_PATH" \
      --n-shards "${#gpus[@]}" --per-label "$PER_LABEL"
  fi
fi
manifest_shards="$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["n_shards"])' "$RUN_DIR/manifest.json")"
if (( manifest_shards != ${#gpus[@]} )); then
  echo "GPU_IDS has ${#gpus[@]} devices but run has $manifest_shards shards" >&2
  exit 1
fi

stages=(extract evaluate)
if [[ -n "$REUSE_FROM" ]]; then stages=(evaluate); fi
for stage in "${stages[@]}"; do
  pids=()
  for shard in "${!gpus[@]}"; do
    gpu="${gpus[$shard]}"
    batch="$ENCODE_BATCH"
    if [[ "$stage" == evaluate ]]; then batch="$DECODE_BATCH"; fi
    CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON_BIN" -m crestfc.fever_relation_usability "$stage" \
      --run-dir "$RUN_DIR" --shard "$shard" --batch-size "$batch" \
      > "$RUN_DIR/logs/${stage}_shard${shard}.log" 2>&1 &
    pids+=("$!")
  done
  failed=0
  for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
  done
  if (( failed )); then
    echo "$stage failed; inspect $RUN_DIR/logs/" >&2
    exit 1
  fi
done

"$PYTHON_BIN" -m crestfc.fever_relation_usability summarize --run-dir "$RUN_DIR"
"$PYTHON_BIN" scripts/analyze_fever_relation_usability.py --run-dir "$RUN_DIR"
