#!/usr/bin/env python3
"""Evaluate frozen Qwen2.5-7B on native HOVER labels by greedy generation."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from transformers import AutoModelForCausalLM, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = "/data/yangjun/.cache/huggingface/models--Qwen--Qwen2.5-7B-Instruct/snapshots/bb46c15ee4bb56c5b63245ef50fd7637234d6f75"
LABELS = ("NOT_SUPPORTED", "SUPPORTED")
PROMPT = (
    "You are an evidence-based fact verification assistant.\n\n"
    "Determine whether the provided evidence sufficiently supports the claim.\n\n"
    "SUPPORTED: The evidence provides sufficient information to establish the claim.\n"
    "NOT_SUPPORTED: The evidence contradicts the claim or does not provide sufficient information to establish it.\n\n"
    "Use only the provided evidence. Output exactly one label: SUPPORTED or NOT_SUPPORTED.\n\n"
    "Claim: {claim}\n\nEvidence: {evidence}\n\nLabel:"
)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", type=Path, default=ROOT / "data/HOVER/data/converted_data/dev.json")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/hover_qwen7b_direct")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="First N rows for a smoke run; 0 means all")
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_new_tokens < 1 or args.limit < 0:
        parser.error("Batch size and max new tokens must be positive; limit must be nonnegative")
    rows = json.loads(args.dev.read_text(encoding="utf-8"))
    if args.limit:
        rows = rows[:args.limit]
    if not rows or any(row.get("label") not in LABELS or not row.get("claim") or not row.get("evidence") for row in rows):
        raise ValueError("HOVER dev rows must contain claim, evidence and native binary label")
    manifest = {
        "model": str(args.model.resolve()),
        "model_config_sha256": sha256(args.model / "config.json"),
        "dev": str(args.dev.resolve()), "dev_sha256": sha256(args.dev),
        "prompt": PROMPT, "decoding": "greedy generation; stop at newline or EOS",
        "parse": "first nonempty line must be exactly one native label", "labels": LABELS,
        "max_new_tokens": args.max_new_tokens, "limit": args.limit, "n_examples": len(rows),
    }
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Existing output uses different model, data or settings")
    else:
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    predictions_path = out / "dev_predictions.jsonl"
    predictions = ([json.loads(line) for line in predictions_path.read_text(encoding="utf-8").splitlines()]
                   if predictions_path.exists() else [])
    if len(predictions) > len(rows) or any(
        item["id"] != row["id"] or item["gold"] != row["label"]
        for item, row in zip(predictions, rows)
    ):
        raise ValueError("Saved predictions do not match current dev rows")

    if len(predictions) < len(rows):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for Qwen2.5-7B inference")
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, use_fast=True)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        newline_ids = []
        for whitespace in ("\n", "\n\n", "\n\n\n"):
            tokens = tokenizer.encode(whitespace, add_special_tokens=False)
            if len(tokens) == 1:
                newline_ids.append(tokens[0])
        model = AutoModelForCausalLM.from_pretrained(
            args.model, local_files_only=True, torch_dtype=torch.bfloat16,
        ).to("cuda:0").eval()
        model.requires_grad_(False)
        with predictions_path.open("a", encoding="utf-8") as stream:
            for start in range(len(predictions), len(rows), args.batch_size):
                batch = rows[start:start + args.batch_size]
                prompts = [PROMPT.format(claim=row["claim"], evidence=row["evidence"]) for row in batch]
                encoded = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt")
                encoded = {key: value.to(model.device) for key, value in encoded.items()}
                with torch.inference_mode():
                    generated = model.generate(
                        **encoded, do_sample=False, max_new_tokens=args.max_new_tokens,
                        temperature=1.0, top_p=1.0, top_k=50,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=[tokenizer.eos_token_id, *newline_ids],
                    )
                texts = tokenizer.batch_decode(generated[:, encoded["input_ids"].shape[1]:],
                                               skip_special_tokens=True)
                for row, raw in zip(batch, texts):
                    answer = raw.strip().splitlines()[0].strip() if raw.strip() else ""
                    predicted = answer if answer in LABELS else "INVALID"
                    item = {"id": row["id"], "gold": row["label"],
                            "predicted": predicted, "raw_output": raw}
                    stream.write(json.dumps(item, ensure_ascii=False) + "\n")
                    predictions.append(item)
                stream.flush()
                if len(predictions) % 100 < args.batch_size or len(predictions) == len(rows):
                    print(f"{len(predictions)}/{len(rows)}", flush=True)

    gold = [item["gold"] for item in predictions]
    pred = [item["predicted"] for item in predictions]
    result = {
        "n_examples": len(rows), "labels": LABELS,
        "accuracy": float(accuracy_score(gold, pred)),
        "macro_f1": float(f1_score(gold, pred, labels=LABELS, average="macro", zero_division=0)),
        "per_class_f1": dict(zip(LABELS, map(float, f1_score(gold, pred, labels=LABELS,
                                                            average=None, zero_division=0)))),
        "invalid_rate": pred.count("INVALID") / len(pred),
        "confusion_labels": (*LABELS, "INVALID"),
        "confusion_matrix": confusion_matrix(gold, pred, labels=(*LABELS, "INVALID")).tolist(),
    }
    (out / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"dev macro-F1={result['macro_f1']:.4f}, accuracy={result['accuracy']:.4f}, "
          f"invalid_rate={result['invalid_rate']:.4f}", flush=True)


if __name__ == "__main__":
    main()
