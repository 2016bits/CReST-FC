"""Experiment 1.2: frozen Qwen same-layer activation transfer for FEVER labels.

The encoder sees only claim/evidence; the decoder sees only a fixed question.
No weights are trained. The binary decoder answer is selected by complete
teacher-forced continuation log probabilities, not by a linear probe.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score

from .fever_relation_layers import DEFAULT_MODEL, ROOT, sha256, write_json, read_json, write_rows, read_rows
from .modeling import get_transformer_blocks, last_nonpadding, load_model, make_patch_hook, temporary_hook


LABELS = ("SUPPORTS", "REFUTES")
ENCODER_TEMPLATE = "claim: {claim}, evidence: {evidence}"
RELATION_ANCHOR_TEMPLATE = "Claim: {claim}\nEvidence: {evidence}\nRelation:"
DECODER_PROMPT = "请问现有evidence是SUPPORTS claim还是REFUTES claim"
CANDIDATE_TEXT = (" SUPPORTS", " REFUTES")


def encoder_prompt(row: dict, template: str = ENCODER_TEMPLATE) -> str:
    return template.format(claim=row["claim"], evidence=row["evidence"])


def select_rows(path: Path, per_label: int, seed: int) -> list[dict]:
    source = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(source, list):
        raise ValueError("Expected dev data as a JSON list")
    rows = []
    for index, item in enumerate(source):
        label = str(item.get("label", "")).upper()
        if label not in LABELS or not isinstance(item.get("claim"), str) or not isinstance(item.get("evidence"), str):
            raise ValueError(f"Invalid example {index}")
        rows.append({"source_row": index, "id": item.get("id", index),
                     "claim": item["claim"], "evidence": item["evidence"], "label": label})
    if per_label:
        rng = random.Random(seed)
        selected = []
        for label in LABELS:
            candidates = [row for row in rows if row["label"] == label]
            rng.shuffle(candidates)
            selected.extend(candidates[:per_label])
        rng.shuffle(selected)
        rows = selected
    return rows


def donor_indices(rows: list[dict], seed: int, labels: tuple[str, str] = LABELS) -> list[int]:
    """Deterministically pick an opposite-label donor with a different claim."""
    rng = random.Random(seed)
    by_label = {label: [i for i, row in enumerate(rows) if row["label"] == label] for label in labels}
    donors = []
    for row in rows:
        other = labels[1] if row["label"] == labels[0] else labels[0]
        candidates = by_label[other]
        if not candidates:
            raise ValueError("Both labels are required for donor controls")
        donor = rng.choice(candidates)
        for _ in range(20):
            if rows[donor]["claim"].strip().casefold() != row["claim"].strip().casefold():
                break
            donor = rng.choice(candidates)
        if rows[donor]["claim"].strip().casefold() == row["claim"].strip().casefold():
            donor = next((i for i in candidates if rows[i]["claim"].strip().casefold()
                          != row["claim"].strip().casefold()), -1)
        if donor < 0:
            raise ValueError("No independent opposite-label donor")
        donors.append(donor)
    return donors


def prepare(args) -> None:
    run = Path(args.run_dir)
    if (run / "manifest.json").exists():
        raise FileExistsError(f"Run already exists: {run}")
    source = Path(args.dev).resolve()
    model = Path(args.model).resolve()
    rows = select_rows(source, args.per_label, args.seed)
    if len(rows) < args.n_shards * 2 or min(Counter(r["label"] for r in rows).values()) < 2:
        raise ValueError("Need at least two examples per label and two per shard")
    donors = donor_indices(rows, args.seed)
    for row, donor in zip(rows, donors):
        row["donor_row"] = donor
    write_rows(run / "data/dev.jsonl", rows)
    write_json(run / "manifest.json", {
        "experiment": "FEVER_E1_2_same_layer_transfer_v1",
        "model": str(model), "model_config_sha256": sha256(model / "config.json"),
        "dev_source": str(source), "dev_source_sha256": sha256(source),
        "encoder_template": ENCODER_TEMPLATE, "decoder_prompt": DECODER_PROMPT,
        "candidate_text": CANDIDATE_TEXT, "labels": LABELS,
        "encoder_read_position": "final_nonpadding_token_block_output",
        "decoder_write_position": "final_question_token_block_output",
        "layer_indexing": "0-based transformer blocks; embedding excluded",
        "tokenizer_add_special_tokens": False, "score": "sum of candidate token log probabilities",
        "decoder_rule": "argmax of two candidate log probabilities",
        "controls": ["no_patch", "opposite_label_donor"],
        "seed": args.seed, "per_label": args.per_label, "n_shards": args.n_shards,
        "n_examples": len(rows), "label_counts": dict(Counter(r["label"] for r in rows)),
        "code_sha256": sha256(Path(__file__)),
    })
    print(f"Prepared {len(rows)} examples across {args.n_shards} shards", flush=True)


def prepare_aligned(args) -> None:
    """Use E1.1 dev activations with the unchanged E1.2 decoder and donors."""
    run = Path(args.run_dir)
    if (run / "manifest.json").exists():
        raise FileExistsError(f"Run already exists: {run}")
    source_run = Path(args.source_run).resolve()
    reference_run = Path(args.reference_run).resolve()
    source = read_json(source_run / "manifest.json")
    reference = read_json(reference_run / "manifest.json")
    if (source["model"] != reference["model"]
            or source["model_config_sha256"] != reference["model_config_sha256"]
            or source["dev_source_sha256"] != reference["dev_source_sha256"]
            or source["n_shards"] != reference["n_shards"]
            or source["dev_n"] != reference["n_examples"]):
        raise ValueError("Source and reference runs differ in model, data, or partitioning")
    if (reference["decoder_prompt"] != DECODER_PROMPT
            or tuple(reference["candidate_text"]) != CANDIDATE_TEXT):
        raise ValueError("Reference decoder protocol differs from this implementation")
    source_rows = read_rows(source_run / "data/dev.jsonl")
    reference_rows = read_rows(reference_run / "data/dev.jsonl")
    if len(source_rows) != len(reference_rows):
        raise ValueError("Dev row counts differ")
    for index, (left, right) in enumerate(zip(source_rows, reference_rows)):
        if (left["id"] != right["id"] or left["claim"] != right["claim"]
                or left["evidence"] != right["evidence"]
                or left["label"].upper() != right["label"]
                or right["source_row"] != index):
            raise ValueError(f"Source/reference row mismatch at {index}")
    n_shards = source["n_shards"]
    for shard in range(n_shards):
        marker = read_json(source_run / "activations" / f"shard{shard}_complete.json")
        if marker["manifest_sha256"] != sha256(source_run / "manifest.json"):
            raise ValueError(f"Source shard {shard} marker has wrong manifest")
        index_rows = read_rows(source_run / "activations" / f"dev_shard{shard}_index.jsonl")
        expected = [(i, row) for i, row in enumerate(reference_rows) if i % n_shards == shard]
        if len(index_rows) != len(expected):
            raise ValueError(f"Source shard {shard} index count differs")
        if any(item["row"] != i or item["id"] != row["id"]
               or item["label"].upper() != row["label"]
               for item, (i, row) in zip(index_rows, expected)):
            raise ValueError(f"Source shard {shard} index order differs")
        array = np.load(source_run / "activations" / f"dev_shard{shard}.npy", mmap_mode="r")
        if array.shape != (len(expected), marker["n_layers"], marker["hidden_size"]):
            raise ValueError(f"Source shard {shard} activation shape differs")
    write_rows(run / "data/dev.jsonl", reference_rows)
    manifest = dict(reference)
    manifest.update({
        "experiment": "FEVER_E1_2_aligned_to_E1_1_v1",
        "encoder_template": source["template"],
        "encoder_read_position": source["read_position"],
        "activation_source_run": str(source_run),
        "activation_source_manifest_sha256": sha256(source_run / "manifest.json"),
        "reference_run": str(reference_run),
        "reference_manifest_sha256": sha256(reference_run / "manifest.json"),
        "previous_encoder_template": reference["encoder_template"],
        "code_sha256": sha256(Path(__file__)),
        "row_alignment_verified": True,
    })
    write_json(run / "manifest.json", manifest)
    print(f"Aligned {len(reference_rows)} dev rows and {n_shards} activation shards", flush=True)


def activation_context(run: Path, manifest: dict) -> tuple[Path, str]:
    if "activation_source_run" in manifest:
        source = Path(manifest["activation_source_run"])
        expected = manifest["activation_source_manifest_sha256"]
        if sha256(source / "manifest.json") != expected:
            raise ValueError("Aligned activation source manifest changed")
        return source, expected
    return run, sha256(run / "manifest.json")


def _shard_rows(run: Path, shard: int, n_shards: int) -> list[tuple[int, dict]]:
    return [(i, row) for i, row in enumerate(read_rows(run / "data/dev.jsonl")) if i % n_shards == shard]


def extract(args) -> None:
    run = Path(args.run_dir)
    manifest = read_json(run / "manifest.json")
    n_shards = manifest["n_shards"]
    if not 0 <= args.shard < n_shards:
        raise ValueError("Invalid shard")
    out = run / "activations"
    marker = out / f"shard{args.shard}_complete.json"
    if marker.exists():
        meta = read_json(marker)
        if meta["manifest_sha256"] == sha256(run / "manifest.json") and (out / meta["array"]).is_file():
            print(f"Shard {args.shard} complete", flush=True)
            return
        raise ValueError("Incompatible extraction marker")
    selected = _shard_rows(run, args.shard, n_shards)
    if not selected:
        raise ValueError("Empty shard")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    model, tokenizer = load_model(manifest["model"], dtype="bfloat16", device="cuda:0")
    model.eval()
    blocks = get_transformer_blocks(model)
    out.mkdir(parents=True, exist_ok=True)
    name = f"dev_shard{args.shard}.npy"
    partial = out / f"{name}.partial"
    if partial.exists():
        partial.unlink()
    array = np.lib.format.open_memmap(partial, mode="w+", dtype="float32",
                                      shape=(len(selected), len(blocks), model.config.hidden_size))
    max_tokens = 0
    for start in range(0, len(selected), args.batch_size):
        batch = selected[start:start + args.batch_size]
        encoded = tokenizer([encoder_prompt(row, manifest["encoder_template"]) for _, row in batch],
                            add_special_tokens=False, padding=True,
                            truncation=False, return_tensors="pt")
        max_tokens = max(max_tokens, int(encoded["attention_mask"].sum(1).max().item()))
        if max_tokens > model.config.max_position_embeddings:
            raise ValueError("Encoder prompt exceeds model context")
        encoded = {key: value.to(model.device) for key, value in encoded.items()}
        positions = last_nonpadding(encoded["attention_mask"])
        captured = [None] * len(blocks)
        handles = []
        for layer, block in enumerate(blocks):
            def hook(_module, _inputs, output, layer=layer):
                hidden = output[0] if isinstance(output, tuple) else output
                captured[layer] = hidden[torch.arange(hidden.shape[0], device=hidden.device), positions].float()
            handles.append(block.register_forward_hook(hook))
        try:
            with torch.inference_mode():
                model.model(**encoded, use_cache=False, return_dict=True)
                array[start:start + len(batch)] = torch.stack(captured, dim=1).cpu().numpy()
        finally:
            for handle in handles:
                handle.remove()
        if start == 0 or (start // args.batch_size) % 100 == 0:
            print(f"shard={args.shard} extract {start+len(batch)}/{len(selected)}", flush=True)
    array.flush()
    del array
    partial.replace(out / name)
    write_json(marker, {"shard": args.shard, "n_shards": n_shards,
                        "n_layers": len(blocks), "hidden_size": model.config.hidden_size,
                        "max_tokens": max_tokens, "array": name,
                        "manifest_sha256": sha256(run / "manifest.json")})
    print(f"Extracted shard {args.shard}", flush=True)


def _candidate_batch(prefix_ids: list[int], candidate_ids: list[list[int]], batch_size: int, pad_id: int, device):
    prefix_length = len(prefix_ids)
    maximum = max(map(len, candidate_ids))
    ids = torch.full((batch_size * 2, prefix_length + maximum), pad_id, dtype=torch.long, device=device)
    attention = torch.zeros_like(ids)
    for i in range(batch_size):
        for label in range(2):
            content = prefix_ids + candidate_ids[label]
            ids[2 * i + label, :len(content)] = torch.as_tensor(content, device=device)
            attention[2 * i + label, :len(content)] = 1
    return ids, attention


@torch.inference_mode()
def score_batch(model, prefix_ids: list[int], candidate_ids: list[list[int]],
                vectors: torch.Tensor | None = None, layer: int | None = None) -> np.ndarray:
    batch_size = 1 if vectors is None else vectors.shape[0]
    ids, attention = _candidate_batch(prefix_ids, candidate_ids, batch_size,
                                      model.config.pad_token_id or 0, model.device)
    if ids.shape[1] > model.config.max_position_embeddings:
        raise ValueError("Decoder prompt exceeds model context")
    if vectors is None:
        hidden = model.model(input_ids=ids, attention_mask=attention,
                             use_cache=False, return_dict=True).last_hidden_state
    else:
        if layer is None or vectors.shape[1] != model.config.hidden_size or not torch.isfinite(vectors).all():
            raise ValueError("Invalid patch vectors")
        source = vectors.to(model.device, model.dtype).repeat_interleave(2, dim=0)
        with temporary_hook(get_transformer_blocks(model)[layer],
                            make_patch_hook(len(prefix_ids) - 1, source)):
            hidden = model.model(input_ids=ids, attention_mask=attention,
                                 use_cache=False, return_dict=True).last_hidden_state
    maximum = max(map(len, candidate_ids))
    logits = model.lm_head(hidden[:, len(prefix_ids)-1:len(prefix_ids)-1+maximum]).float()
    logp = logits.log_softmax(dim=-1)
    scores = torch.empty((batch_size, 2), device=model.device, dtype=torch.float32)
    for i in range(batch_size):
        for label, tokens in enumerate(candidate_ids):
            positions = torch.arange(len(tokens), device=model.device)
            targets = torch.as_tensor(tokens, device=model.device)
            scores[i, label] = logp[2*i+label, positions, targets].sum()
    return scores.cpu().numpy()


def evaluate(args) -> None:
    run = Path(args.run_dir)
    manifest = read_json(run / "manifest.json")
    labels = tuple(manifest["labels"])
    if len(labels) != 2:
        raise ValueError("Expected two decoder labels")
    n_shards = manifest["n_shards"]
    if not 0 <= args.shard < n_shards:
        raise ValueError("Invalid shard")
    out = run / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    selected = _shard_rows(run, args.shard, n_shards)
    activation_run, activation_manifest_sha = activation_context(run, manifest)
    metas = [read_json(activation_run / "activations" / f"shard{i}_complete.json") for i in range(n_shards)]
    if any(m["manifest_sha256"] != activation_manifest_sha for m in metas):
        raise ValueError("Activation manifest mismatch")
    if len({(m["n_layers"], m["hidden_size"]) for m in metas}) != 1:
        raise ValueError("Activation shapes differ")
    arrays = [np.load(activation_run / "activations" / m.get("array", f"dev_shard{i}.npy"), mmap_mode="r")
              for i, m in enumerate(metas)]
    if any(len(array) != len(_shard_rows(run, i, n_shards)) for i, array in enumerate(arrays)):
        raise ValueError("Activation row counts differ")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    model, tokenizer = load_model(manifest["model"], dtype="bfloat16", device="cuda:0")
    model.eval()
    if manifest.get("decoder_format", "plain") == "chat":
        prefix = tokenizer.apply_chat_template(
            [{"role": "user", "content": manifest["decoder_prompt"]}],
            tokenize=True, add_generation_prompt=True)
    elif manifest.get("decoder_format", "plain") == "plain":
        prefix = tokenizer(manifest["decoder_prompt"], add_special_tokens=False).input_ids
    else:
        raise ValueError(f"Unknown decoder format: {manifest['decoder_format']}")
    candidates = [tokenizer(text, add_special_tokens=False).input_ids for text in manifest["candidate_text"]]
    if not prefix or any(not tokens for tokens in candidates):
        raise ValueError("Empty decoder tokens")
    n_layers = len(get_transformer_blocks(model))
    if n_layers != metas[0]["n_layers"]:
        raise ValueError("Model layer count differs from activations")
    base_path = out / f"baseline_shard{args.shard}.jsonl"
    if not base_path.exists():
        base = score_batch(model, prefix, candidates)[0]
        write_rows(base_path, [{"row": index, "id": row["id"], "gold": row["label"],
                                "scores": base.tolist(), "predicted": labels[int(np.argmax(base))]}
                               for index, row in selected])
    for layer in range(n_layers):
        target = out / f"layer{layer:02d}_shard{args.shard}.jsonl"
        if target.exists():
            if len(read_rows(target)) != len(selected):
                raise ValueError(f"Incomplete existing layer file: {target}")
            print(f"shard={args.shard} layer={layer:02d} reused", flush=True)
            continue
        records = []
        for start in range(0, len(selected), args.batch_size):
            batch = selected[start:start + args.batch_size]
            own = np.stack([arrays[args.shard][index // n_shards, layer] for index, _ in batch])
            donors = np.stack([arrays[row["donor_row"] % n_shards][row["donor_row"] // n_shards, layer]
                               for _, row in batch])
            own_scores = score_batch(model, prefix, candidates,
                                     torch.as_tensor(own, device=model.device), layer)
            donor_scores = score_batch(model, prefix, candidates,
                                       torch.as_tensor(donors, device=model.device), layer)
            for (index, row), scores, control in zip(batch, own_scores, donor_scores):
                records.append({"row": index, "id": row["id"], "gold": row["label"],
                                "donor_row": row["donor_row"],
                                "own_scores": scores.tolist(), "own_prediction": labels[int(np.argmax(scores))],
                                "donor_scores": control.tolist(),
                                "donor_prediction": labels[int(np.argmax(control))]})
        temporary = target.with_suffix(".partial")
        write_rows(temporary, records)
        temporary.replace(target)
        print(f"shard={args.shard} layer={layer:02d} evaluated {len(records)}", flush=True)


def summarize(args) -> None:
    run = Path(args.run_dir)
    manifest = read_json(run / "manifest.json")
    labels = tuple(manifest["labels"])
    rows = read_rows(run / "data/dev.jsonl")
    out = run / "evaluation"
    n_shards = manifest["n_shards"]
    activation_run, activation_manifest_sha = activation_context(run, manifest)
    metas = [read_json(activation_run / "activations" / f"shard{i}_complete.json") for i in range(n_shards)]
    if any(m["manifest_sha256"] != activation_manifest_sha for m in metas):
        raise ValueError("Activation manifest mismatch")
    n_layers = metas[0]["n_layers"]
    baseline = [item for shard in range(n_shards)
                for item in read_rows(out / f"baseline_shard{shard}.jsonl")]
    if len(baseline) != len(rows) or {item["row"] for item in baseline} != set(range(len(rows))):
        raise ValueError("Baseline rows incomplete")
    baseline.sort(key=lambda x: x["row"])
    gold = [row["label"] for row in rows]
    base_pred = [item["predicted"] for item in baseline]
    base_acc = accuracy_score(gold, base_pred)
    records = []
    for layer in range(n_layers):
        items = [item for shard in range(n_shards)
                 for item in read_rows(out / f"layer{layer:02d}_shard{shard}.jsonl")]
        if len(items) != len(rows) or {item["row"] for item in items} != set(range(len(rows))):
            raise ValueError(f"Layer {layer} rows incomplete")
        items.sort(key=lambda x: x["row"])
        if any(item["gold"] != rows[i]["label"] or item["donor_row"] != rows[i]["donor_row"]
               for i, item in enumerate(items)):
            raise ValueError(f"Layer {layer} row alignment error")
        own = [item["own_prediction"] for item in items]
        donor = [item["donor_prediction"] for item in items]
        donor_gold = [rows[row["donor_row"]]["label"] for row in rows]
        own_margin = [item["own_scores"][0] - item["own_scores"][1] for item in items]
        donor_margin = [item["donor_scores"][0] - item["donor_scores"][1] for item in items]
        records.append({"layer": layer,
                        "own_accuracy": float(accuracy_score(gold, own)),
                        "own_macro_f1": float(f1_score(gold, own, labels=labels, average="macro")),
                        "own_balanced_accuracy": float(balanced_accuracy_score(gold, own)),
                        "own_margin_auc": float(roc_auc_score([label == labels[0] for label in gold], own_margin)),
                        "donor_label_follow_rate": float(accuracy_score(donor_gold, donor)),
                        "donor_margin_auc": float(roc_auc_score([label == labels[0] for label in donor_gold], donor_margin)),
                        "donor_original_gold_accuracy": float(accuracy_score(gold, donor)),
                        "own_donor_flip_rate": float(np.mean(np.array(own) != np.array(donor))),
                        "own_confusion_label_order": confusion_matrix(gold, own, labels=labels).tolist()})
    ranked = sorted(records, key=lambda r: (r["own_macro_f1"], r["donor_label_follow_rate"]), reverse=True)
    auc_ranked = sorted(records, key=lambda r: r["own_margin_auc"], reverse=True)
    with (out / "layer_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    write_json(out / "summary.json", {
        "n_examples": len(rows), "baseline_accuracy": float(base_acc),
        "label_order": labels,
        "baseline_prediction": base_pred[0], "best_layer": ranked[0]["layer"],
        "best": ranked[0], "ranked_layers": ranked,
        "best_auc_layer": auc_ranked[0]["layer"], "best_auc": auc_ranked[0],
        "auc_ranked_layers": auc_ranked,
        "selection_metric": "own_macro_f1", "donor_control": "opposite-label independent sample",
        "interpretation": "Same-layer one-token activation transfer into a fixed decoder question. "
                          "A high own score and donor-label follow rate indicate decoder-usable label information "
                          "under this intervention; neither proves a unique causal storage layer."})
    print(f"Best layer={ranked[0]['layer']} own_macro_f1={ranked[0]['own_macro_f1']:.4f} "
          f"donor_follow={ranked[0]['donor_label_follow_rate']:.4f} baseline={base_acc:.4f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "prepare-aligned", "extract", "evaluate", "summarize"):
        command = sub.add_parser(name)
        command.add_argument("--run-dir", default="outputs/fever_relation_usability")
        if name == "prepare":
            command.add_argument("--dev", default=str(ROOT / "data/FEVER/converted_data/dev.json"))
            command.add_argument("--model", default=DEFAULT_MODEL)
            command.add_argument("--n-shards", type=int, default=6)
            command.add_argument("--per-label", type=int, default=0)
            command.add_argument("--seed", type=int, default=42)
        elif name == "prepare-aligned":
            command.add_argument("--source-run", default="outputs/fever_relation_layers")
            command.add_argument("--reference-run", default="outputs/fever_relation_usability")
        elif name in {"extract", "evaluate"}:
            command.add_argument("--shard", type=int, required=True)
            command.add_argument("--batch-size", type=int, default=4 if name == "extract" else 8)
    args = parser.parse_args()
    {"prepare": prepare, "prepare-aligned": prepare_aligned,
     "extract": extract, "evaluate": evaluate, "summarize": summarize}[args.command](args)


if __name__ == "__main__":
    main()
