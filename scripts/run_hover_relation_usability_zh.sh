#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHON_BIN="${PYTHON_BIN:-/data/yangjun/.conda/envs/llama/bin/python}"
MODEL_PATH="${MODEL_PATH:-/data/yangjun/.cache/huggingface/models--Qwen--Qwen2.5-7B-Instruct/snapshots/bb46c15ee4bb56c5b63245ef50fd7637234d6f75}"
RUN_DIR="${RUN_DIR:-outputs/hover_relation_usability_zh}"
GPU_IDS="${GPU_IDS:-2,3,4,5,6,7}"
ENCODE_BATCH="${ENCODE_BATCH:-4}"
DECODE_BATCH="${DECODE_BATCH:-8}"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

IFS=',' read -r -a gpus <<< "$GPU_IDS"
if (( ${#gpus[@]} == 0 )); then
  echo "GPU_IDS must contain at least one GPU" >&2
  exit 1
fi
mkdir -p "$RUN_DIR/logs"
if [[ ! -f "$RUN_DIR/manifest.json" ]]; then
  "$PYTHON_BIN" scripts/prepare_hover_relation_usability_zh.py \
    --run-dir "$RUN_DIR" --model "$MODEL_PATH" --n-shards "${#gpus[@]}"
fi
"$PYTHON_BIN" - "$RUN_DIR/manifest.json" "$MODEL_PATH" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
model = Path(sys.argv[2])
for path, expected in ((Path(manifest["dev_source"]), manifest["dev_source_sha256"]),
                       (model / "config.json", manifest["model_config_sha256"])):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Run input has changed: {path}")
PY
manifest_shards="$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["n_shards"])' "$RUN_DIR/manifest.json")"
if (( manifest_shards != ${#gpus[@]} )); then
  echo "Run has $manifest_shards shards but GPU_IDS has ${#gpus[@]} devices" >&2
  exit 1
fi

for stage in extract evaluate; do
  pids=()
  for shard in "${!gpus[@]}"; do
    batch="$ENCODE_BATCH"
    if [[ "$stage" == evaluate ]]; then batch="$DECODE_BATCH"; fi
    CUDA_VISIBLE_DEVICES="${gpus[$shard]}" "$PYTHON_BIN" -m crestfc.fever_relation_usability "$stage" \
      --run-dir "$RUN_DIR" --shard "$shard" --batch-size "$batch" \
      > "$RUN_DIR/logs/${stage}_shard${shard}.log" 2>&1 &
    pids+=("$!")
  done
  failed=0
  for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
  if (( failed )); then
    echo "$stage failed; inspect $RUN_DIR/logs/" >&2
    exit 1
  fi
done

"$PYTHON_BIN" -m crestfc.fever_relation_usability summarize --run-dir "$RUN_DIR"
"$PYTHON_BIN" scripts/analyze_fever_relation_usability.py --run-dir "$RUN_DIR"
