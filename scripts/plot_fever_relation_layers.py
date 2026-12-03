#!/usr/bin/env python3
"""Plot dev macro-F1 from a completed FEVER relation layer run."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default="outputs/fever_relation_layers")
    parser.add_argument("--refined", action="store_true",
                        help="Plot the continued-optimization probe results")
    args = parser.parse_args()
    analysis = Path(args.run_dir) / "analysis"
    manifest = json.loads((Path(args.run_dir) / "manifest.json").read_text())
    dataset = manifest.get("dataset", "FEVER")
    prefix = "refined_" if args.refined else ""
    with (analysis / f"{prefix}layer_metrics.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    summary = json.loads((analysis / f"{prefix}summary.json").read_text())
    layers = [int(row["layer"]) for row in rows]
    scores = [float(row["macro_f1"]) for row in rows]
    best = summary["best"]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(layers, scores, marker="o", markersize=3.5, linewidth=1.7, color="#175a9d")
    ax.scatter([best["layer"]], [best["macro_f1"]], color="#c93131", s=50, zorder=3)
    ax.annotate(f"Best: layer {best['layer']} ({best['macro_f1']:.3f})",
                (best["layer"], best["macro_f1"]), xytext=(-155, -32),
                textcoords="offset points", arrowprops={"arrowstyle": "->", "color": "#444"})
    ax.set(xlabel="Qwen2.5-7B transformer block (0-based)", ylabel=f"{dataset} dev macro-F1",
           title=f"{dataset} linear decodability of claim–evidence relation")
    ax.set_xticks(layers[::2])
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(analysis / f"{prefix}layer_macro_f1.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
