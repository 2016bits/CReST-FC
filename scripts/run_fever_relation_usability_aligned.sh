#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHON_BIN="${PYTHON_BIN:-/data/yangjun/.conda/envs/llama/bin/python}"
RUN_DIR="${RUN_DIR:-outputs/fever_relation_usability_aligned}"
SOURCE_RUN="${SOURCE_RUN:-outputs/fever_relation_layers}"
REFERENCE_RUN="${REFERENCE_RUN:-outputs/fever_relation_usability}"
GPU_IDS="${GPU_IDS:-2,3,4,5,6,7}"
DECODE_BATCH="${DECODE_BATCH:-8}"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

IFS=',' read -r -a gpus <<< "$GPU_IDS"
if (( ${#gpus[@]} == 0 )); then
  echo "GPU_IDS must contain at least one GPU" >&2
  exit 1
fi
mkdir -p "$RUN_DIR/logs"
if [[ ! -f "$RUN_DIR/manifest.json" ]]; then
  "$PYTHON_BIN" -m crestfc.fever_relation_usability prepare-aligned \
    --run-dir "$RUN_DIR" --source-run "$SOURCE_RUN" --reference-run "$REFERENCE_RUN"
fi
manifest_shards="$($PYTHON_BIN -c 'import json,sys; print(json.load(open(sys.argv[1]))["n_shards"])' "$RUN_DIR/manifest.json")"
if (( manifest_shards != ${#gpus[@]} )); then
  echo "GPU_IDS has ${#gpus[@]} devices but run has $manifest_shards shards" >&2
  exit 1
fi

pids=()
for shard in "${!gpus[@]}"; do
  CUDA_VISIBLE_DEVICES="${gpus[$shard]}" "$PYTHON_BIN" -m crestfc.fever_relation_usability evaluate \
    --run-dir "$RUN_DIR" --shard "$shard" --batch-size "$DECODE_BATCH" \
    > "$RUN_DIR/logs/evaluate_shard${shard}.log" 2>&1 &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
  wait "$pid" || failed=1
done
if (( failed )); then
  echo "Aligned evaluation failed; inspect $RUN_DIR/logs/" >&2
  exit 1
fi

"$PYTHON_BIN" -m crestfc.fever_relation_usability summarize --run-dir "$RUN_DIR"
"$PYTHON_BIN" scripts/analyze_fever_relation_usability.py --run-dir "$RUN_DIR"
"$PYTHON_BIN" scripts/compare_fever_relation_usability.py \
  --reference-run "$REFERENCE_RUN" --aligned-run "$RUN_DIR"
"$PYTHON_BIN" scripts/plot_fever_relation_alignment.py --run-dir "$RUN_DIR"
