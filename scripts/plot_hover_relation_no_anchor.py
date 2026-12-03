#!/usr/bin/env python3
"""Plot the aligned HoVer E1.1 probe and E1.2 decoder curves."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe-run", default="outputs/hover_relation_layers_no_anchor")
    parser.add_argument("--usability-run", default="outputs/hover_relation_usability_no_anchor")
    args = parser.parse_args()
    probe = list(csv.DictReader((Path(args.probe_run) / "analysis/refined_probe_scores.csv").open()))
    usability = list(csv.DictReader((Path(args.usability_run) / "evaluation/layer_metrics.csv").open()))
    layers = [int(row["layer"]) for row in probe]
    if layers != [int(row["layer"]) for row in usability]:
        raise ValueError("Layer indexes differ")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharex=True)
    axes[0].plot(layers, [float(r["macro_f1"]) for r in probe], marker="o", ms=3,
                 label="E1.1 linear probe")
    axes[0].plot(layers, [float(r["own_macro_f1"]) for r in usability], marker="o", ms=3,
                 label="E1.2 decoder output")
    axes[0].axhline(.5, color="gray", linestyle="--", lw=1, label="balanced random baseline")
    axes[0].set(ylabel="Dev macro-F1", title="Label predictions")
    axes[0].legend()
    axes[1].plot(layers, [float(r["auc"]) for r in probe], marker="o", ms=3,
                 label="E1.1 probe")
    axes[1].plot(layers, [float(r["own_margin_auc"]) for r in usability], marker="o", ms=3,
                 label="E1.2 decoder scores")
    axes[1].axhline(.5, color="gray", linestyle="--", lw=1)
    axes[1].set(ylabel="Dev ROC AUC", title="Score discrimination")
    axes[1].legend()
    for ax in axes:
        ax.set(xlabel="Qwen2.5-7B block (0-based)")
        ax.set_xticks(range(0, 28, 2))
        ax.grid(alpha=.25)
    fig.tight_layout()
    path = Path(args.usability_run) / "evaluation/e1_1_vs_e1_2.png"
    fig.savefig(path, dpi=180)
    print(path)


if __name__ == "__main__":
    main()
