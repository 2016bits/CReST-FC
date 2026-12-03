#!/usr/bin/env python3
"""Continue HoVer layer probe fitting from saved checkpoints and rescore dev."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

from crestfc.fever_relation_layers import load_layer, read_json, read_rows, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="outputs/hover_relation_layers_no_anchor")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-iter", type=int, default=300)
    parser.add_argument("--layers", nargs="+", type=int, help="Refine only specified layers for validation")
    args = parser.parse_args()
    run = Path(args.run_dir)
    manifest = read_json(run / "manifest.json")
    if manifest["dataset"] != "HOVER" or tuple(manifest["labels"]) != ("NOT_SUPPORTED", "SUPPORTED"):
        raise ValueError("Expected HoVer no-anchor two-label probe run")
    expected = read_rows(run / "data/dev.jsonl")
    out = run / "analysis"
    refined = out / "probes_refined"
    refined.mkdir(exist_ok=True)
    metrics = []
    n_layers = read_json(run / "activations/shard0_complete.json")["n_layers"]
    selected_layers = args.layers if args.layers is not None else range(n_layers)
    if any(not 0 <= layer < n_layers for layer in selected_layers):
        raise ValueError("Invalid layer index")
    for layer in selected_layers:
        train, train_index = load_layer(run, "train", layer, manifest["n_shards"])
        dev, dev_index = load_layer(run, "dev", layer, manifest["n_shards"])
        if len(dev_index) != len(expected) or {r["row"] for r in dev_index} != set(range(len(expected))):
            raise ValueError(f"Layer {layer} dev index mismatch")
        checkpoint = np.load(out / "probes" / f"layer{layer:02d}.npz")
        mean, scale = checkpoint["mean"], checkpoint["scale"]
        x = torch.as_tensor((train - mean) / scale, dtype=torch.float32, device=args.device)
        v = torch.as_tensor((dev - mean) / scale, dtype=torch.float32, device=args.device)
        y_train = np.asarray([r["label"] == "SUPPORTED" for r in train_index], dtype=np.int64)
        y_dev = np.asarray([r["label"] == "SUPPORTED" for r in dev_index], dtype=np.int64)
        y = torch.as_tensor(y_train, dtype=torch.float32, device=args.device)
        counts = np.bincount(y_train, minlength=2)
        weights = torch.as_tensor(len(y_train) / (2 * counts[y_train]), dtype=torch.float32, device=args.device)
        weight_sum = weights.sum()
        coef = torch.nn.Parameter(torch.as_tensor(checkpoint["coef"], dtype=torch.float32, device=args.device).clone())
        bias = torch.nn.Parameter(torch.as_tensor(checkpoint["intercept"], dtype=torch.float32, device=args.device).reshape(()).clone())
        optimizer = torch.optim.LBFGS([coef, bias], lr=1.0, max_iter=args.max_iter,
                                      tolerance_grad=1e-6, tolerance_change=1e-9,
                                      history_size=100, line_search_fn="strong_wolfe")

        def closure():
            optimizer.zero_grad(set_to_none=True)
            losses = torch.nn.functional.binary_cross_entropy_with_logits(x.mv(coef) + bias, y,
                                                                           reduction="none")
            objective = (losses * weights).sum() / weight_sum
            objective = objective + coef.square().sum() * (0.5 / (0.1 * weight_sum))
            objective.backward()
            return objective

        with torch.enable_grad():
            initial_loss = float(closure().detach())
            optimizer.step(closure)
            final_loss = float(closure().detach())
            grad_norm = float(torch.linalg.vector_norm(coef.grad).detach())
        with torch.inference_mode():
            pred = ((v.mv(coef) + bias) >= 0).to(torch.int64).cpu().numpy()
        record = {"layer": layer, "accuracy": float(accuracy_score(y_dev, pred)),
                  "macro_f1": float(f1_score(y_dev, pred, labels=[0, 1], average="macro")),
                  "balanced_accuracy": float(balanced_accuracy_score(y_dev, pred)),
                  "additional_iterations": int(optimizer.state[coef]["n_iter"]),
                  "initial_loss": initial_loss, "final_loss": final_loss,
                  "gradient_norm": grad_norm, "converged": optimizer.state[coef]["n_iter"] < args.max_iter,
                  "n_train": len(train_index), "n_dev": len(dev_index),
                  "confusion_label_order": confusion_matrix(y_dev, pred, labels=[0, 1]).tolist()}
        np.savez_compressed(refined / f"layer{layer:02d}.npz", mean=mean, scale=scale,
                            coef=coef.detach().cpu().numpy(),
                            intercept=np.asarray(bias.detach().cpu().item()),
                            metadata=json.dumps({"layer": layer, "labels": manifest["labels"],
                                                 "source_checkpoint": f"analysis/probes/layer{layer:02d}.npz",
                                                 "additional_max_iter": args.max_iter,
                                                 "method": "warm-start balanced logistic regression C=0.1"}))
        metrics.append(record)
        write_json(out / "refined_progress.json", {"completed_layers": len(metrics), "metrics": metrics})
        print(f"layer={layer:02d} f1={record['macro_f1']:.4f} iter={record['additional_iterations']} "
              f"loss={initial_loss:.6f}->{final_loss:.6f} grad={grad_norm:.3g}", flush=True)
        del train, dev, x, v, y, coef, bias, optimizer
        torch.cuda.empty_cache()
    if args.layers is not None:
        return
    with (out / "refined_layer_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    best = max(metrics, key=lambda item: (item["macro_f1"], item["balanced_accuracy"]))
    write_json(out / "refined_summary.json", {"best_layer": best["layer"], "best": best,
                                                  "ranked_layers": sorted(metrics, key=lambda r: r["macro_f1"], reverse=True),
                                                  "selection_metric": "dev_macro_f1",
                                                  "checkpoint_dir": "analysis/probes_refined"})
    print(f"Best refined layer: {best['layer']} macro-F1={best['macro_f1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
