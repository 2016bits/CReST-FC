#!/usr/bin/env python3
"""Score refined HoVer linear probes and quantify dev layer selection."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from crestfc.fever_relation_layers import load_layer, read_json, read_rows, write_json, write_rows


def macro_f1_binary(pred: np.ndarray, gold: np.ndarray) -> np.ndarray:
    tp = np.count_nonzero(pred & gold, axis=-1)
    tn = np.count_nonzero(~pred & ~gold, axis=-1)
    errors = np.count_nonzero(pred ^ gold, axis=-1)
    return 0.5 * (2 * tp / (2 * tp + errors) + 2 * tn / (2 * tn + errors))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="outputs/hover_relation_layers_no_anchor")
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    run = Path(args.run_dir)
    manifest = read_json(run / "manifest.json")
    dev = read_rows(run / "data/dev.jsonl")
    gold = np.array([row["label"] == "SUPPORTED" for row in dev])
    bad_rows = {entry[0] for entry in read_json(run / "data/dev_evidence_audit.json")["bad_rows"]}
    clean = np.array([i not in bad_rows for i in range(len(dev))])
    n_layers = read_json(run / "activations/shard0_complete.json")["n_layers"]
    predictions, metrics = [], []
    out = run / "analysis"
    for layer in range(n_layers):
        x, index = load_layer(run, "dev", layer, manifest["n_shards"])
        ck = np.load(out / "probes_refined" / f"layer{layer:02d}.npz")
        scores = ((x - ck["mean"]) / ck["scale"]) @ ck["coef"] + float(ck["intercept"])
        pred = scores >= 0
        if len(index) != len(dev) or {r["row"] for r in index} != set(range(len(dev))):
            raise ValueError(f"Layer {layer} dev index mismatch")
        ordered = sorted(zip(index, pred, scores), key=lambda item: item[0]["row"])
        pred = np.array([p for _, p, _ in ordered], dtype=bool)
        scores = np.array([s for _, _, s in ordered], dtype=np.float64)
        if any(row["id"] != dev[i]["id"] or row["label"] != dev[i]["label"]
               for i, (row, _, _) in enumerate(ordered)):
            raise ValueError(f"Layer {layer} dev row alignment mismatch")
        write_rows(out / f"refined_dev_predictions_layer{layer:02d}.jsonl",
                   [{"row": i, "id": dev[i]["id"], "gold": dev[i]["label"],
                     "predicted": "SUPPORTED" if pred[i] else "NOT_SUPPORTED",
                     "score": float(scores[i])} for i in range(len(dev))])
        record = {"layer": layer, "n_dev": len(dev),
                  "accuracy": float(accuracy_score(gold, pred)),
                  "macro_f1": float(f1_score(gold, pred, average="macro")),
                  "auc": float(roc_auc_score(gold, scores)),
                  "clean_n_dev": int(clean.sum()),
                  "clean_macro_f1": float(f1_score(gold[clean], pred[clean], average="macro")),
                  "clean_auc": float(roc_auc_score(gold[clean], scores[clean]))}
        metrics.append(record)
        predictions.append(pred)
        print(f"layer={layer:02d} macro-F1={record['macro_f1']:.4f} clean={record['clean_macro_f1']:.4f}", flush=True)
    with (out / "refined_probe_scores.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    selected = max(metrics, key=lambda row: row["macro_f1"])
    pred = np.stack(predictions)
    rng = np.random.default_rng(args.seed)
    observed = selected["macro_f1"]
    null_max = np.empty(args.resamples)
    bootstrap = np.empty(args.resamples)
    best_pred = pred[selected["layer"]]
    for b in range(args.resamples):
        null_max[b] = macro_f1_binary(pred, rng.permutation(gold)).max()
        sample = rng.integers(0, len(gold), len(gold))
        bootstrap[b] = macro_f1_binary(best_pred[sample], gold[sample])
    write_json(out / "refined_selection_uncertainty.json", {
        "selected_layer": selected["layer"], "observed_macro_f1": observed,
        "selection_metric": "max dev macro-F1 over 28 layers",
        "permutation_resamples": args.resamples, "bootstrap_resamples": args.resamples,
        "max_macro_f1_permutation_p": float((1 + (null_max >= observed).sum()) / (args.resamples + 1)),
        "selected_macro_f1_bootstrap_ci95": np.quantile(bootstrap, [.025, .975]).tolist(),
        "seed": args.seed,
    })
    write_json(out / "refined_probe_summary.json", {
        "best_layer": selected["layer"], "best": selected,
        "ranked_layers": sorted(metrics, key=lambda row: row["macro_f1"], reverse=True),
        "checkpoint_dir": "analysis/probes_refined",
        "selection_metric": "dev_macro_f1",
        "note": "Linear decodability, not causal localization; dev used for selection.",
    })
    print(f"Best layer={selected['layer']} macro-F1={observed:.4f}", flush=True)


if __name__ == "__main__":
    main()
