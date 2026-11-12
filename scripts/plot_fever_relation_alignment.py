#!/usr/bin/env python3
"""Plot paired FEVER E1.2 results before and after E1.1 encoder alignment."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default="outputs/fever_relation_usability_aligned")
    args = parser.parse_args()
    out = Path(args.run_dir) / "evaluation"
    with (out / "comparison_by_layer.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    layers = [int(row["layer"]) for row in rows]
    old = [float(row["reference_macro_f1"]) for row in rows]
    new = [float(row["aligned_macro_f1"]) for row in rows]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(layers, old, marker=".", label="Original encoder prompt")
    ax.plot(layers, new, marker=".", label="E1.1 aligned encoder prompt")
    ax.axvline(19, color="gray", linestyle=":", linewidth=1,
               label="E1.1 probe best layer (19)")
    ax.scatter([20], [new[20]], color="#c93131", s=45, zorder=3)
    ax.annotate(f"Layer 20: {new[20]:.3f}", (20, new[20]), xytext=(-125, 18),
                textcoords="offset points", arrowprops={"arrowstyle": "->"})
    ax.set(xlabel="Qwen2.5-7B transformer block (0-based)",
           ylabel="FEVER dev macro-F1", title="Decoder usability after encoder prompt alignment")
    ax.set_xticks(layers[::2])
    ax.grid(alpha=.2)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "comparison_curve.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
