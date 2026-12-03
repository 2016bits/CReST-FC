"""Frozen Qwen2.5-7B layer probes with configurable claim/evidence templates.

Usage: PYTHONPATH=src python -m crestfc.fever_relation_layers {prepare,extract,fit}
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

from .fever_probe import fit_probe
from .modeling import get_transformer_blocks, last_nonpadding, load_model


ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = "Claim: {claim}\nEvidence: {evidence}\nRelation:"
LABELS = ("refutes", "supports")  # fit_probe uses 0/1; positive class is supports.
DEFAULT_MODEL = "/data/yangjun/.cache/huggingface/models--Qwen--Qwen2.5-7B-Instruct/snapshots/bb46c15ee4bb56c5b63245ef50fd7637234d6f75"


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prompt(row: dict, template: str = TEMPLATE) -> str:
    return template.format(claim=row["claim"], evidence=row["evidence"])


def rows_from_source(path: Path, cap_per_label: int, seed: int,
                     labels: tuple[str, str] = LABELS, evidence_key: str = "evidence") -> list[dict]:
    source = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(source, list):
        raise ValueError(f"Expected a JSON list: {path}")
    rows = []
    for index, item in enumerate(source):
        if item.get("label") not in labels:
            raise ValueError(f"Unknown label at {path}:{index}: {item.get('label')}")
        if not isinstance(item.get("claim"), str) or not isinstance(item.get(evidence_key), str):
            raise ValueError(f"Claim and evidence must be strings at {path}:{index}")
        rows.append({"id": item.get("id", index), "claim": item["claim"],
                     "evidence": item[evidence_key], "label": item["label"]})
    if cap_per_label:
        rng = random.Random(seed)
        selected = []
        for label in labels:
            candidates = [row for row in rows if row["label"] == label]
            rng.shuffle(candidates)
            selected.extend(candidates[:cap_per_label])
        rng.shuffle(selected)
        rows = selected
    return rows


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def prepare(args) -> None:
    run = Path(args.run_dir)
    if (run / "manifest.json").exists():
        raise FileExistsError(f"Run already prepared: {run}. Choose a new --run-dir.")
    train_source, dev_source = Path(args.train), Path(args.dev)
    labels = tuple(args.labels)
    if len(set(labels)) != 2:
        raise ValueError("Probe requires two distinct labels")
    if args.template.count("{claim}") != 1 or args.template.count("{evidence}") != 1:
        raise ValueError("Template must contain one claim and one evidence placeholder")
    train = rows_from_source(train_source, args.train_per_label, args.seed, labels, args.evidence_key)
    dev = rows_from_source(dev_source, args.dev_per_label, args.seed, labels, args.evidence_key)
    # A claim appearing in both splits can leak its label into the probe.
    dev_claims = {row["claim"].strip().casefold() for row in dev}
    before = len(train)
    train = [row for row in train if row["claim"].strip().casefold() not in dev_claims]
    if min(Counter(row["label"] for row in train).values()) < 2:
        raise ValueError("Each training class needs at least two examples")
    if min(Counter(row["label"] for row in dev).values()) < 2:
        raise ValueError("Each dev class needs at least two examples")
    write_rows(run / "data/train.jsonl", train)
    write_rows(run / "data/dev.jsonl", dev)
    write_json(run / "manifest.json", {
        "model": str(Path(args.model).resolve()), "model_config_sha256": sha256(Path(args.model) / "config.json"),
        "train_source": str(train_source.resolve()), "train_source_sha256": sha256(train_source),
        "dev_source": str(dev_source.resolve()), "dev_source_sha256": sha256(dev_source),
        "dataset": args.dataset, "template": args.template, "evidence_key": args.evidence_key,
        "tokenizer_add_special_tokens": False,
        "read_position": "final_nonpadding_token", "layer_indexing": "0-based transformer blocks (embedding excluded)",
        "labels": labels, "seed": args.seed, "n_shards": args.n_shards,
        "train_n": len(train), "dev_n": len(dev),
        "train_labels": dict(Counter(row["label"] for row in train)),
        "dev_labels": dict(Counter(row["label"] for row in dev)),
        "dropped_train_claim_overlap": before - len(train),
        "train_per_label": args.train_per_label, "dev_per_label": args.dev_per_label,
        "code_sha256": sha256(Path(__file__)),
    })
    print(f"Prepared {run}: train={len(train)}, dev={len(dev)}, dropped_overlap={before-len(train)}", flush=True)


def extract(args) -> None:
    run = Path(args.run_dir)
    manifest = read_json(run / "manifest.json")
    shard, n_shards = args.shard, manifest["n_shards"]
    if not 0 <= shard < n_shards:
        raise ValueError(f"shard must be in [0,{n_shards})")
    out = run / "activations"
    marker = out / f"shard{shard}_complete.json"
    if marker.exists():
        meta = read_json(marker)
        if meta["manifest_sha256"] == sha256(run / "manifest.json") and all((out / f).is_file() for f in meta["files"]):
            print(f"Shard {shard} complete", flush=True)
            return
        raise ValueError(f"Incompatible or incomplete marker: {marker}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to extract Qwen activations")
    model, tokenizer = load_model(manifest["model"], dtype="bfloat16", device="cuda:0")
    model.eval()
    blocks = get_transformer_blocks(model)
    n_layers, hidden = len(blocks), model.config.hidden_size
    out.mkdir(parents=True, exist_ok=True)
    files = []
    max_tokens = 0
    for split in ("train", "dev"):
        rows = read_rows(run / f"data/{split}.jsonl")
        selected = [(index, row) for index, row in enumerate(rows) if index % n_shards == shard]
        if not selected:
            raise ValueError(f"Empty {split} shard {shard}")
        index_name = f"{split}_shard{shard}_index.jsonl"
        write_rows(out / index_name, [{"row": i, "id": row["id"], "label": row["label"]} for i, row in selected])
        files.append(index_name)
        name = f"{split}_shard{shard}.npy"
        partial = out / f"{name}.partial"
        if partial.exists():
            partial.unlink()
        array = np.lib.format.open_memmap(partial, mode="w+", dtype="float32",
                                          shape=(len(selected), n_layers, hidden))
        for start in range(0, len(selected), args.batch_size):
            batch = selected[start:start + args.batch_size]
            encoded = tokenizer([prompt(row, manifest["template"]) for _, row in batch], add_special_tokens=False,
                                padding=True, truncation=False, return_tensors="pt")
            tokens = int(encoded["attention_mask"].sum(1).max().item())
            max_tokens = max(max_tokens, tokens)
            if tokens > model.config.max_position_embeddings:
                raise ValueError(f"Prompt of {tokens} tokens exceeds context window")
            encoded = {key: value.to(model.device) for key, value in encoded.items()}
            positions = last_nonpadding(encoded["attention_mask"])
            captured = [None] * n_layers
            handles = []
            for layer, block in enumerate(blocks):
                def capture(_module, _inputs, output, layer=layer):
                    h = output[0] if isinstance(output, tuple) else output
                    captured[layer] = h[torch.arange(h.shape[0], device=h.device), positions].float()
                handles.append(block.register_forward_hook(capture))
            try:
                with torch.inference_mode():
                    model.model(**encoded, use_cache=False, return_dict=True)
                    array[start:start + len(batch)] = torch.stack(captured, dim=1).cpu().numpy()
            finally:
                for handle in handles:
                    handle.remove()
            if start == 0 or (start // args.batch_size) % 100 == 0:
                print(f"shard={shard} {split} {start+len(batch)}/{len(selected)} max_tokens={max_tokens}", flush=True)
        array.flush()
        del array
        partial.replace(out / name)
        files.append(name)
    write_json(marker, {"shard": shard, "n_shards": n_shards, "n_layers": n_layers,
                        "hidden_size": hidden, "max_tokens": max_tokens,
                        "manifest_sha256": sha256(run / "manifest.json"), "files": files})
    print(f"Completed shard {shard}", flush=True)


def load_layer(run: Path, split: str, layer: int, n_shards: int):
    arrays, index = [], []
    for shard in range(n_shards):
        path = run / "activations"
        rows = read_rows(path / f"{split}_shard{shard}_index.jsonl")
        values = np.load(path / f"{split}_shard{shard}.npy", mmap_mode="r")
        if len(rows) != values.shape[0]:
            raise ValueError(f"Activation/index mismatch: {split} shard {shard}")
        arrays.append(np.asarray(values[:, layer, :], dtype=np.float32))
        index.extend(rows)
    return np.concatenate(arrays), index


def fit(args) -> None:
    run = Path(args.run_dir)
    manifest = read_json(run / "manifest.json")
    labels = tuple(manifest["labels"])
    n_shards = manifest["n_shards"]
    meta = [read_json(run / "activations" / f"shard{i}_complete.json") for i in range(n_shards)]
    if any(m["manifest_sha256"] != sha256(run / "manifest.json") for m in meta):
        raise ValueError("Activation manifest mismatch")
    if len({(m["n_layers"], m["hidden_size"]) for m in meta}) != 1:
        raise ValueError("Activation dimensions differ across shards")
    n_layers = meta[0]["n_layers"]
    expected_dev = read_rows(run / "data/dev.jsonl")
    expected_train = read_rows(run / "data/train.jsonl")
    cached = {}
    if args.cache_activations_in_ram:
        for split in ("train", "dev"):
            arrays = []
            index = []
            for shard in range(n_shards):
                path = run / "activations"
                values = np.load(path / f"{split}_shard{shard}.npy")
                rows = read_rows(path / f"{split}_shard{shard}_index.jsonl")
                if values.shape != (len(rows), n_layers, meta[0]["hidden_size"]):
                    raise ValueError(f"Activation/index shape mismatch: {split} shard {shard}")
                arrays.append(values)
                index.extend(rows)
                print(f"Cached {split} shard={shard} shape={values.shape}", flush=True)
            cached[split] = (arrays, index)
    out = run / "analysis"
    probes = out / "probes"
    probes.mkdir(parents=True, exist_ok=True)
    metrics = []
    for layer in range(n_layers):
        if cached:
            train_arrays, train_index = cached["train"]
            dev_arrays, dev_index = cached["dev"]
            x_train = np.concatenate([array[:, layer, :] for array in train_arrays])
            x_dev = np.concatenate([array[:, layer, :] for array in dev_arrays])
        else:
            x_train, train_index = load_layer(run, "train", layer, n_shards)
            x_dev, dev_index = load_layer(run, "dev", layer, n_shards)
        for split, index, expected in (("train", train_index, expected_train), ("dev", dev_index, expected_dev)):
            if len(index) != len(expected) or len({r["row"] for r in index}) != len(expected):
                raise ValueError(f"Incomplete or duplicated {split} row indexes")
            if any(r["label"] != expected[r["row"]]["label"] or r["id"] != expected[r["row"]]["id"] for r in index):
                raise ValueError(f"{split} index differs from prepared source")
        y_train = np.array([labels.index(row["label"]) for row in train_index], dtype=np.int64)
        y_dev = np.array([labels.index(row["label"]) for row in dev_index], dtype=np.int64)
        pred, score, parameters = fit_probe(x_train, y_train, x_dev, y_dev, manifest["seed"],
                                            args.probe_device, return_parameters=True)
        checkpoint = probes / f"layer{layer:02d}.npz"
        np.savez_compressed(checkpoint, mean=parameters["mean"], scale=parameters["scale"],
                            coef=parameters["coef"], intercept=parameters["intercept"],
                            metadata=json.dumps({"layer": layer, "labels": labels,
                                                 "manifest_sha256": sha256(run / "manifest.json"),
                                                 "method": "balanced logistic regression C=0.1",
                                                 "read_position": manifest["read_position"]}))
        record = {"layer": layer, **score,
                  "n_train": len(train_index), "n_dev": len(dev_index),
                  "confusion_label_order": confusion_matrix(y_dev, pred, labels=[0, 1]).tolist()}
        metrics.append(record)
        write_rows(out / f"dev_predictions_layer{layer:02d}.jsonl",
                   [{"row": item["row"], "id": item["id"], "gold": item["label"],
                     "predicted": labels[int(p)]} for item, p in zip(dev_index, pred)])
        write_json(out / "progress.json", {"completed_layers": len(metrics), "metrics": metrics})
        print(f"layer={layer:02d} dev_macro_f1={score['macro_f1']:.4f} accuracy={score['accuracy']:.4f}", flush=True)
        del x_train, x_dev
    ranked = sorted(metrics, key=lambda row: (row["macro_f1"], row["balanced_accuracy"]), reverse=True)
    with (out / "layer_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    write_json(out / "summary.json", {"best_layer": ranked[0]["layer"], "best": ranked[0],
                                      "ranked_layers": ranked, "selection_metric": "dev_macro_f1",
                                      "interpretation": "Linear decodability; not causal localization. Dev was used for selection."})
    print(f"Best layer: {ranked[0]['layer']} (dev macro-F1={ranked[0]['macro_f1']:.4f})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "extract", "fit"):
        command = sub.add_parser(name)
        command.add_argument("--run-dir", default="outputs/fever_relation_layers")
        if name == "prepare":
            command.add_argument("--train", default=str(ROOT / "data/FEVER/converted_data/train.json"))
            command.add_argument("--dev", default=str(ROOT / "data/FEVER/converted_data/dev.json"))
            command.add_argument("--model", default=DEFAULT_MODEL)
            command.add_argument("--n-shards", type=int, default=6)
            command.add_argument("--train-per-label", type=int, default=0)
            command.add_argument("--dev-per-label", type=int, default=0)
            command.add_argument("--seed", type=int, default=42)
            command.add_argument("--dataset", default="FEVER")
            command.add_argument("--labels", nargs=2, default=LABELS)
            command.add_argument("--template", default=TEMPLATE)
            command.add_argument("--evidence-key", default="evidence")
        elif name == "extract":
            command.add_argument("--shard", type=int, required=True)
            command.add_argument("--batch-size", type=int, default=4)
        else:
            command.add_argument("--probe-device", default="cuda:0")
            command.add_argument("--cache-activations-in-ram", action="store_true")
    args = parser.parse_args()
    {"prepare": prepare, "extract": extract, "fit": fit}[args.command](args)


if __name__ == "__main__":
    main()
