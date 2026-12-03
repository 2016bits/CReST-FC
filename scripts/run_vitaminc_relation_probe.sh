#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHON_BIN="${PYTHON_BIN:-/data/yangjun/.conda/envs/llama/bin/python}"
MODEL_PATH="${MODEL_PATH:-/data/yangjun/.cache/huggingface/models--Qwen--Qwen2.5-7B-Instruct/snapshots/bb46c15ee4bb56c5b63245ef50fd7637234d6f75}"
RUN_DIR="${RUN_DIR:-outputs/vitaminc_relation_layers}"
GPU_IDS="${GPU_IDS:-0,1,2}"
BATCH_SIZE="${BATCH_SIZE:-16}"
REFINE="${REFINE:-0}"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

IFS=',' read -r -a gpus <<< "$GPU_IDS"
if (( ${#gpus[@]} == 0 )); then
  echo "GPU_IDS must contain at least one GPU" >&2
  exit 1
fi
mkdir -p "$RUN_DIR/logs"
if [[ ! -f "$RUN_DIR/manifest.json" ]]; then
  "$PYTHON_BIN" -m crestfc.fever_relation_layers prepare \
    --run-dir "$RUN_DIR" --dataset VitaminC --model "$MODEL_PATH" \
    --train data/VitaminC/converted_data/train_2.json \
    --dev data/VitaminC/converted_data/dev_2.json \
    --labels REFUTES SUPPORTS --evidence-key gold_evidence \
    --template $'Claim: {claim}\nEvidence: {evidence}' \
    --n-shards "${#gpus[@]}"
fi
"$PYTHON_BIN" - "$RUN_DIR/manifest.json" "$MODEL_PATH" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

m = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if (m.get("dataset") != "VitaminC" or m.get("evidence_key") != "gold_evidence"
        or m.get("template") != "Claim: {claim}\nEvidence: {evidence}"
        or m.get("labels") != ["REFUTES", "SUPPORTS"]):
    raise ValueError("Existing run has a different dataset, evidence field, template, or labels")
for path, expected in ((Path(m["train_source"]), m["train_source_sha256"]),
                       (Path(m["dev_source"]), m["dev_source_sha256"]),
                       (Path(sys.argv[2]) / "config.json", m["model_config_sha256"])):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Run input has changed: {path}")
PY
manifest_shards="$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["n_shards"])' "$RUN_DIR/manifest.json")"
if (( manifest_shards != ${#gpus[@]} )); then
  echo "Run has $manifest_shards shards but GPU_IDS has ${#gpus[@]} devices" >&2
  exit 1
fi

pids=()
for shard in "${!gpus[@]}"; do
  CUDA_VISIBLE_DEVICES="${gpus[$shard]}" "$PYTHON_BIN" -m crestfc.fever_relation_layers extract \
    --run-dir "$RUN_DIR" --shard "$shard" --batch-size "$BATCH_SIZE" \
    > "$RUN_DIR/logs/extract_shard${shard}.log" 2>&1 &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
if (( failed )); then
  echo "Activation extraction failed; inspect $RUN_DIR/logs/" >&2
  exit 1
fi

if [[ ! -f "$RUN_DIR/analysis/summary.json" ]]; then
  CUDA_VISIBLE_DEVICES="${gpus[0]}" "$PYTHON_BIN" -m crestfc.fever_relation_layers fit \
    --run-dir "$RUN_DIR" --probe-device cuda:0 --cache-activations-in-ram \
    > "$RUN_DIR/logs/fit.log" 2>&1
fi
"$PYTHON_BIN" scripts/plot_fever_relation_layers.py --run-dir "$RUN_DIR"
if [[ "$REFINE" == 1 ]]; then
  if [[ ! -f "$RUN_DIR/analysis/refined_summary.json" ]]; then
    CUDA_VISIBLE_DEVICES="${gpus[0]}" "$PYTHON_BIN" scripts/refine_vitaminc_relation_probes.py \
      --run-dir "$RUN_DIR" > "$RUN_DIR/logs/refine.log" 2>&1
  fi
  "$PYTHON_BIN" scripts/plot_fever_relation_layers.py --run-dir "$RUN_DIR" --refined
fi
