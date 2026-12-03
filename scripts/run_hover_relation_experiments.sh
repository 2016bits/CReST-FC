#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHON_BIN="${PYTHON_BIN:-/data/yangjun/.conda/envs/llama/bin/python}"
MODEL_PATH="${MODEL_PATH:-/data/yangjun/.cache/huggingface/models--Qwen--Qwen2.5-7B-Instruct/snapshots/bb46c15ee4bb56c5b63245ef50fd7637234d6f75}"
PROBE_RUN="${PROBE_RUN:-outputs/hover_relation_layers_no_anchor}"
USABILITY_RUN="${USABILITY_RUN:-outputs/hover_relation_usability_no_anchor}"
GPU_IDS="${GPU_IDS:-2,3,4,5,6,7}"
ENCODE_BATCH="${ENCODE_BATCH:-4}"
DECODE_BATCH="${DECODE_BATCH:-8}"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
IFS=',' read -r -a gpus <<< "$GPU_IDS"
if (( ${#gpus[@]} == 0 )); then
  echo "GPU_IDS must contain at least one GPU" >&2
  exit 1
fi

mkdir -p "$PROBE_RUN/logs" "$USABILITY_RUN/logs"
if [[ ! -f "$PROBE_RUN/manifest.json" ]]; then
  "$PYTHON_BIN" -m crestfc.fever_relation_layers prepare \
    --run-dir "$PROBE_RUN" --dataset HOVER --model "$MODEL_PATH" \
    --train data/HOVER/data/converted_data/train.json \
    --dev data/HOVER/data/converted_data/dev.json \
    --labels NOT_SUPPORTED SUPPORTED \
    --template $'Claim: {claim}\nEvidence: {evidence}' \
    --n-shards "${#gpus[@]}"
fi
probe_shards="$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["n_shards"])' "$PROBE_RUN/manifest.json")"
if (( probe_shards != ${#gpus[@]} )); then
  echo "Probe run has $probe_shards shards but GPU_IDS has ${#gpus[@]} devices" >&2
  exit 1
fi
if [[ ! -f "$PROBE_RUN/data/dev_evidence_audit.json" ]]; then
  "$PYTHON_BIN" scripts/audit_hover_converted_evidence.py --run-dir "$PROBE_RUN"
fi

pids=()
for shard in "${!gpus[@]}"; do
  CUDA_VISIBLE_DEVICES="${gpus[$shard]}" "$PYTHON_BIN" -m crestfc.fever_relation_layers extract \
    --run-dir "$PROBE_RUN" --shard "$shard" --batch-size "$ENCODE_BATCH" \
    > "$PROBE_RUN/logs/extract_shard${shard}.log" 2>&1 &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
  wait "$pid" || failed=1
done
if (( failed )); then
  echo "HoVer activation extraction failed; inspect $PROBE_RUN/logs/" >&2
  exit 1
fi

# Fit and save one linear classifier for every layer before reporting E1.1.
if [[ ! -f "$PROBE_RUN/analysis/summary.json" ]]; then
  CUDA_VISIBLE_DEVICES="${gpus[0]}" "$PYTHON_BIN" -m crestfc.fever_relation_layers fit \
    --run-dir "$PROBE_RUN" --probe-device cuda:0 \
    > "$PROBE_RUN/logs/fit.log" 2>&1
fi
if [[ ! -f "$PROBE_RUN/analysis/refined_summary.json" ]]; then
  CUDA_VISIBLE_DEVICES="${gpus[0]}" "$PYTHON_BIN" scripts/refine_hover_relation_probes.py \
    --run-dir "$PROBE_RUN" > "$PROBE_RUN/logs/refine.log" 2>&1
fi
if [[ ! -f "$PROBE_RUN/analysis/refined_probe_summary.json" ]]; then
  "$PYTHON_BIN" scripts/analyze_hover_relation_probes.py --run-dir "$PROBE_RUN" \
    > "$PROBE_RUN/logs/analyze_refined.log" 2>&1
fi

if [[ "${PROBE_ONLY:-0}" == "1" ]]; then
  "$PYTHON_BIN" - "$PROBE_RUN" <<'PY'
import json
import sys
from pathlib import Path

run = Path(sys.argv[1])
result = json.loads((run / "analysis/refined_probe_summary.json").read_text())
best = result["best"]
print(f"HOVER E1.1: best layer={best['layer']}, "
      f"dev macro-F1={best['macro_f1']:.4f}, "
      f"accuracy={best['accuracy']:.4f}, AUC={best['auc']:.4f}")
PY
  exit 0
fi

if [[ ! -f "$USABILITY_RUN/manifest.json" ]]; then
  "$PYTHON_BIN" -m crestfc.hover_relation_usability \
    --run-dir "$USABILITY_RUN" --probe-run "$PROBE_RUN"
fi
usability_shards="$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["n_shards"])' "$USABILITY_RUN/manifest.json")"
if (( usability_shards != ${#gpus[@]} )); then
  echo "Usability run has $usability_shards shards but GPU_IDS has ${#gpus[@]} devices" >&2
  exit 1
fi

if [[ ! -f "$USABILITY_RUN/evaluation/summary.json" ]]; then
  pids=()
  for shard in "${!gpus[@]}"; do
    CUDA_VISIBLE_DEVICES="${gpus[$shard]}" "$PYTHON_BIN" -m crestfc.fever_relation_usability evaluate \
      --run-dir "$USABILITY_RUN" --shard "$shard" --batch-size "$DECODE_BATCH" \
      > "$USABILITY_RUN/logs/evaluate_shard${shard}.log" 2>&1 &
    pids+=("$!")
  done
  failed=0
  for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
  done
  if (( failed )); then
    echo "HoVer decoder evaluation failed; inspect $USABILITY_RUN/logs/" >&2
    exit 1
  fi
fi

"$PYTHON_BIN" -m crestfc.fever_relation_usability summarize --run-dir "$USABILITY_RUN"
"$PYTHON_BIN" scripts/analyze_fever_relation_usability.py --run-dir "$USABILITY_RUN"
"$PYTHON_BIN" scripts/plot_hover_relation_no_anchor.py \
  --probe-run "$PROBE_RUN" --usability-run "$USABILITY_RUN"
