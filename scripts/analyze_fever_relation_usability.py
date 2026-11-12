#!/usr/bin/env python3
"""Selection-adjusted uncertainty and plot for FEVER experiment 1.2."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def macro_f1(pred, truth):
    tp = pred @ truth
    predicted_positive = pred.sum(axis=1)
    actual_positive = truth.sum()
    n = len(truth)
    tn = n - predicted_positive - actual_positive + tp
    return 0.5 * (2 * tp / (predicted_positive + actual_positive)
                  + 2 * tn / (2 * n - predicted_positive - actual_positive))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default="outputs/fever_relation_usability")
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    run = Path(args.run_dir)
    manifest = json.loads((run / "manifest.json").read_text())
    positive_label = manifest["labels"][0]
    dataset_name = manifest.get("dataset", "FEVER")
    summary = json.loads((run / "evaluation/summary.json").read_text())
    rows = read_rows(run / "data/dev.jsonl")
    y = np.array([row["label"] == positive_label for row in rows], dtype=np.int32)
    own, donor, margins = [], [], []
    for layer in range(len(summary["ranked_layers"])):
        items = [item for shard in range(manifest["n_shards"])
                 for item in read_rows(run / f"evaluation/layer{layer:02d}_shard{shard}.jsonl")]
        items.sort(key=lambda item: item["row"])
        if len(items) != len(rows) or [item["row"] for item in items] != list(range(len(rows))):
            raise ValueError(f"Layer {layer} rows are incomplete")
        own.append([item["own_prediction"] == positive_label for item in items])
        donor.append([item["donor_prediction"] == positive_label for item in items])
        margins.append([item["own_scores"][0] - item["own_scores"][1] for item in items])
    own = np.asarray(own, dtype=np.int32)
    donor = np.asarray(donor, dtype=np.int32)
    ranks = rankdata(np.asarray(margins), axis=1)
    positives = int(y.sum())
    negatives = len(y) - positives
    def auc_for_labels(labels):
        return ((ranks @ labels - positives * (positives + 1) / 2)
                / (positives * negatives))
    observed_auc = auc_for_labels(y)
    best = summary["best_layer"]
    observed = macro_f1(own, y)
    rng = np.random.default_rng(args.seed)
    null_max, null_max_auc = [], []
    for _ in range(args.resamples):
        shuffled = rng.permutation(y)
        null_max.append(float(macro_f1(own, shuffled).max()))
        null_max_auc.append(float(auc_for_labels(shuffled).max()))
    bootstrap = []
    for _ in range(args.resamples):
        indices = rng.integers(0, len(y), len(y))
        bootstrap.append((float(macro_f1(own[best:best+1, indices], y[indices])[0]),
                          float((donor[best, indices] == 1 - y[indices]).mean())))
    bootstrap = np.asarray(bootstrap)
    report = {
        "selected_layer": best,
        "selection_metric": "max dev macro-F1 over all layers",
        "observed_macro_f1": float(observed.max()),
        "permutation_resamples": args.resamples,
        "bootstrap_resamples": args.resamples,
        "seed": args.seed,
        "max_macro_f1_permutation_p": float((1 + np.count_nonzero(np.asarray(null_max) >= observed.max()))
                                             / (args.resamples + 1)),
        "null_max_macro_f1_q95": float(np.quantile(null_max, .95)),
        "selected_auc_layer": int(np.argmax(observed_auc)),
        "observed_max_margin_auc": float(observed_auc.max()),
        "max_auc_permutation_p": float((1 + np.count_nonzero(np.asarray(null_max_auc) >= observed_auc.max()))
                                       / (args.resamples + 1)),
        "null_max_auc_q95": float(np.quantile(null_max_auc, .95)),
        "selected_macro_f1_bootstrap_ci95": np.quantile(bootstrap[:, 0], [.025, .975]).tolist(),
        "selected_donor_follow_bootstrap_ci95": np.quantile(bootstrap[:, 1], [.025, .975]).tolist(),
    }
    (run / "evaluation/selection_uncertainty.json").write_text(json.dumps(report, indent=2) + "\n")

    ordered = sorted(summary["ranked_layers"], key=lambda item: item["layer"])
    layers = [item["layer"] for item in ordered]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(layers, [item["own_macro_f1"] for item in ordered], marker=".",
            label="Own source → gold (macro-F1)")
    ax.plot(layers, [item["donor_label_follow_rate"] for item in ordered], marker=".",
            label="Opposite-label donor → donor label (accuracy)")
    ax.axhline(.5, color="gray", linestyle="--", linewidth=1, label="Balanced chance level")
    ax.scatter([best], [summary["best"]["own_macro_f1"]], color="#c93131", zorder=3)
    ax.set(xlabel="Qwen2.5-7B transformer block (0-based)", ylabel="Dev score",
           title=f"{dataset_name} relation label usability under same-layer vector transfer")
    ax.set_xticks(layers[::2])
    ax.grid(alpha=.2)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(run / "evaluation/layer_usability.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(range(len(observed_auc)), observed_auc, marker="o", markersize=3,
            color="#175a9d")
    ax.axhline(.5, color="gray", linestyle="--", linewidth=1)
    best_auc = int(np.argmax(observed_auc))
    ax.scatter([best_auc], [observed_auc[best_auc]], color="#c93131", s=45, zorder=3)
    ax.set(xlabel="Qwen2.5-7B transformer block (0-based)",
           ylabel="Dev ROC AUC of label log-probability margin",
           title=f"{dataset_name} relation label score information by layer")
    ax.set_xticks(list(range(0, len(observed_auc), 2)))
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(run / "evaluation/layer_information_auc.png", dpi=180)
    plt.close(fig)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
