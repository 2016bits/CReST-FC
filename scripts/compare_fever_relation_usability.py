#!/usr/bin/env python3
"""Paired comparison of original and E1.1-aligned FEVER usability runs."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


LABELS = ("SUPPORTS", "REFUTES")


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def predictions(run, layer, shards):
    items = [item for shard in range(shards)
             for item in read_rows(run / f"evaluation/layer{layer:02d}_shard{shard}.jsonl")]
    items.sort(key=lambda item: item["row"])
    return items


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-run", default="outputs/fever_relation_usability")
    parser.add_argument("--aligned-run", default="outputs/fever_relation_usability_aligned")
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    reference, aligned = Path(args.reference_run), Path(args.aligned_run)
    ref_manifest = json.loads((reference / "manifest.json").read_text())
    aligned_manifest = json.loads((aligned / "manifest.json").read_text())
    if (aligned_manifest["reference_manifest_sha256"]
            != hashlib.sha256((reference / "manifest.json").read_bytes()).hexdigest()):
        raise ValueError("Reference run manifest changed")
    shards = ref_manifest["n_shards"]
    if aligned_manifest["n_shards"] != shards:
        raise ValueError("Shard counts differ")
    ref_rows = read_rows(reference / "data/dev.jsonl")
    aligned_rows = read_rows(aligned / "data/dev.jsonl")
    if ref_rows != aligned_rows:
        raise ValueError("Evaluation rows or donor mapping differ")
    truth = [row["label"] for row in ref_rows]
    records = []
    prespecified_predictions = None
    for layer in range(28):
        before = predictions(reference, layer, shards)
        after = predictions(aligned, layer, shards)
        if len(before) != len(truth) or len(after) != len(truth):
            raise ValueError(f"Layer {layer} prediction count differs")
        if any((a["row"], a["id"], a["gold"], a["donor_row"])
               != (b["row"], b["id"], b["gold"], b["donor_row"])
               for a, b in zip(before, after)):
            raise ValueError(f"Layer {layer} row alignment differs")
        before_pred = [row["own_prediction"] for row in before]
        after_pred = [row["own_prediction"] for row in after]
        before_donor = [row["donor_prediction"] for row in before]
        after_donor = [row["donor_prediction"] for row in after]
        donor_truth = [ref_rows[row["donor_row"]]["label"] for row in before]
        before_f1 = f1_score(truth, before_pred, labels=LABELS, average="macro")
        after_f1 = f1_score(truth, after_pred, labels=LABELS, average="macro")
        records.append({
            "layer": layer,
            "reference_macro_f1": before_f1,
            "aligned_macro_f1": after_f1,
            "macro_f1_delta": after_f1 - before_f1,
            "reference_accuracy": accuracy_score(truth, before_pred),
            "aligned_accuracy": accuracy_score(truth, after_pred),
            "aligned_donor_follow": accuracy_score(donor_truth, after_donor),
            "donor_follow_delta": accuracy_score(donor_truth, after_donor)
                                  - accuracy_score(donor_truth, before_donor),
            "changed_prediction_rate": float(np.mean(np.asarray(before_pred) != np.asarray(after_pred))),
        })
        if layer == 19:
            prespecified_predictions = (np.asarray(before_pred), np.asarray(after_pred))
    with (aligned / "evaluation/comparison_by_layer.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    rng = np.random.default_rng(42)
    gold = np.asarray(truth)
    differences = []
    for _ in range(args.bootstrap):
        index = rng.integers(0, len(gold), len(gold))
        old, new = prespecified_predictions
        differences.append(f1_score(gold[index], new[index], labels=LABELS, average="macro")
                           - f1_score(gold[index], old[index], labels=LABELS, average="macro"))
    best = max(records, key=lambda item: item["aligned_macro_f1"])
    report = {
        "n_examples": len(truth),
        "matched_decoder_and_donors": True,
        "only_changed_input": "encoder prompt and its cached final-token layer vector",
        "prespecified_layer_19": records[19],
        "layer_19_paired_macro_f1_delta_ci95": np.quantile(differences, [.025, .975]).tolist(),
        "best_aligned_layer_exploratory": best,
        "all_layers": records,
    }
    (aligned / "evaluation/comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Layer 19: {records[19]['reference_macro_f1']:.4f} → "
          f"{records[19]['aligned_macro_f1']:.4f}; "
          f"best aligned layer={best['layer']} F1={best['aligned_macro_f1']:.4f}")


if __name__ == "__main__":
    main()
