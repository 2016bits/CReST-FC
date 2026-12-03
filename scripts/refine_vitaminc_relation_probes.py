#!/usr/bin/env python3
"""Continue all VitaminC layer probes from the initial warm starts."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("outputs/vitaminc_relation_layers"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-iter", type=int, default=300)
    args = parser.parse_args()
    run = args.run_dir
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    labels = tuple(manifest["labels"])
    if manifest.get("dataset") != "VitaminC" or labels != ("REFUTES", "SUPPORTS"):
        raise ValueError("Expected VitaminC SUPPORTS/REFUTES probe run")
    n_layers = json.loads((run / "activations/shard0_complete.json").read_text())["n_layers"]
    arrays = {}
    indexes = {}
    for split in ("train", "dev"):
        arrays[split] = []
        indexes[split] = []
        for shard in range(manifest["n_shards"]):
            root = run / "activations"
            array = np.load(root / f"{split}_shard{shard}.npy")
            index = read_rows(root / f"{split}_shard{shard}_index.jsonl")
            if array.shape != (len(index), n_layers, 3584):
                raise ValueError(f"Activation shape mismatch: {split} shard {shard}")
            arrays[split].append(array)
            indexes[split].extend(index)
            print(f"Cached {split} shard={shard}", flush=True)
        expected = read_rows(run / f"data/{split}.jsonl")
        if len(indexes[split]) != len(expected) or {item["row"] for item in indexes[split]} != set(range(len(expected))):
            raise ValueError(f"Incomplete {split} indexes")
        if any(item["id"] != expected[item["row"]]["id"] or
               item["label"] != expected[item["row"]]["label"] for item in indexes[split]):
            raise ValueError(f"Misaligned {split} indexes")
    y_train = np.array([labels.index(item["label"]) for item in indexes["train"]], dtype=np.int64)
    y_dev = np.array([labels.index(item["label"]) for item in indexes["dev"]], dtype=np.int64)
    y = torch.as_tensor(y_train, dtype=torch.float32, device=args.device)
    counts = np.bincount(y_train, minlength=2)
    weights = torch.as_tensor(len(y_train) / (2 * counts[y_train]), dtype=torch.float32, device=args.device)
    weight_sum = weights.sum()
    out = run / "analysis"
    refined = out / "probes_refined"
    refined.mkdir(parents=True, exist_ok=True)
    records = []
    for layer in range(n_layers):
        metrics_file = out / f"refined_layer{layer:02d}_metrics.json"
        checkpoint_file = refined / f"layer{layer:02d}.npz"
        if metrics_file.is_file() and checkpoint_file.is_file():
            records.append(json.loads(metrics_file.read_text()))
            print(f"layer={layer:02d} reused", flush=True)
            continue
        ck = np.load(out / "probes" / f"layer{layer:02d}.npz")
        mean, scale = ck["mean"], ck["scale"]
        train = np.concatenate([array[:, layer, :] for array in arrays["train"]])
        dev = np.concatenate([array[:, layer, :] for array in arrays["dev"]])
        x = torch.as_tensor((train - mean) / scale, dtype=torch.float32, device=args.device)
        v = torch.as_tensor((dev - mean) / scale, dtype=torch.float32, device=args.device)
        coef = torch.nn.Parameter(torch.as_tensor(ck["coef"], dtype=torch.float32, device=args.device).clone())
        bias = torch.nn.Parameter(torch.as_tensor(ck["intercept"], dtype=torch.float32, device=args.device).reshape(()).clone())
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
        with torch.inference_mode():
            scores = (v.mv(coef) + bias).cpu().numpy()
        pred = (scores >= 0).astype(np.int64)
        record = {"layer": layer, "accuracy": float(accuracy_score(y_dev, pred)),
                  "macro_f1": float(f1_score(y_dev, pred, average="macro")),
                  "auc": float(roc_auc_score(y_dev, scores)),
                  "confusion_label_order": confusion_matrix(y_dev, pred, labels=[0, 1]).tolist(),
                  "additional_iterations": int(optimizer.state[coef]["n_iter"]),
                  "converged": optimizer.state[coef]["n_iter"] < args.max_iter,
                  "initial_loss": initial_loss, "final_loss": final_loss,
                  "n_train": len(y_train), "n_dev": len(y_dev)}
        np.savez_compressed(checkpoint_file, mean=mean, scale=scale,
                            coef=coef.detach().cpu().numpy(),
                            intercept=np.asarray(bias.detach().cpu().item()),
                            metadata=json.dumps({"layer": layer, "labels": labels,
                                                 "source_checkpoint": f"analysis/probes/layer{layer:02d}.npz",
                                                 "method": "warm-start balanced logistic regression C=0.1",
                                                 "max_additional_iterations": args.max_iter}))
        write_json(metrics_file, record)
        records.append(record)
        print(f"layer={layer:02d} macro_f1={record['macro_f1']:.4f} auc={record['auc']:.4f} "
              f"iter={record['additional_iterations']} loss={initial_loss:.6f}->{final_loss:.6f}", flush=True)
        del train, dev, x, v, coef, bias, optimizer
        torch.cuda.empty_cache()
    with (out / "refined_layer_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    best = max(records, key=lambda row: row["macro_f1"])
    write_json(out / "refined_summary.json", {
        "best_layer": best["layer"], "best": best,
        "ranked_layers": sorted(records, key=lambda row: row["macro_f1"], reverse=True),
        "selection_metric": "dev_macro_f1",
        "fit_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    })
    print(f"Best refined layer={best['layer']} dev macro-F1={best['macro_f1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
