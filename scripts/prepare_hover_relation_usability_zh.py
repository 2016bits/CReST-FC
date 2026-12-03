#!/usr/bin/env python3
"""Prepare HOVER E1.2 with the requested claim/evidence and Chinese question."""

import argparse
import json
from collections import Counter
from pathlib import Path

from crestfc.fever_relation_layers import DEFAULT_MODEL, ROOT, sha256, write_json, write_rows
from crestfc.fever_relation_usability import donor_indices


LABELS = ("SUPPORTED", "NOT_SUPPORTED")
ENCODER_TEMPLATE = "claim: {claim}, evidence: {evidence}"
DECODER_PROMPT = (
    "如果证据足以支持 claim 的全部必要事实，输出 SUPPORTED。\n"
    "如果证据与 claim 存在矛盾，或者不足以支持 claim，输出 NOT_SUPPORTED。"
)
CANDIDATES = ("SUPPORTED", "NOT_SUPPORTED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "outputs/hover_relation_usability_zh")
    parser.add_argument("--dev", type=Path, default=ROOT / "data/HOVER/data/converted_data/dev.json")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--n-shards", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run = args.run_dir
    if (run / "manifest.json").exists():
        raise FileExistsError(f"Run already prepared: {run}")
    if args.n_shards < 1:
        parser.error("--n-shards must be positive")
    source = json.loads(args.dev.read_text(encoding="utf-8"))
    if not isinstance(source, list):
        raise ValueError("Expected dev JSON array")
    rows = []
    for index, item in enumerate(source):
        if (item.get("label") not in LABELS or not isinstance(item.get("claim"), str)
                or not isinstance(item.get("evidence"), str) or not item["claim"] or not item["evidence"]):
            raise ValueError(f"Invalid HOVER dev row {index}")
        rows.append({"source_row": index, "id": item["id"], "claim": item["claim"],
                     "evidence": item["evidence"], "label": item["label"]})
    if len(rows) < 2 * args.n_shards or set(row["label"] for row in rows) != set(LABELS):
        raise ValueError("Need both labels and at least two examples per shard")
    for row, donor in zip(rows, donor_indices(rows, args.seed, LABELS)):
        row["donor_row"] = donor
    write_rows(run / "data/dev.jsonl", rows)
    write_json(run / "manifest.json", {
        "experiment": "HOVER_E1_2_requested_zh_v1", "dataset": "HOVER",
        "model": str(args.model.resolve()),
        "model_config_sha256": sha256(args.model / "config.json"),
        "dev_source": str(args.dev.resolve()), "dev_source_sha256": sha256(args.dev),
        "encoder_template": ENCODER_TEMPLATE,
        "decoder_prompt": DECODER_PROMPT, "decoder_format": "chat",
        "candidate_text": CANDIDATES, "labels": LABELS,
        "label_semantics": "SUPPORTED vs NOT_SUPPORTED; NOT_SUPPORTED includes contradiction or insufficient evidence",
        "encoder_read_position": "final_nonpadding_token_block_output",
        "decoder_write_position": "final_question_token_block_output",
        "layer_indexing": "0-based transformer blocks; embedding excluded",
        "tokenizer_add_special_tokens": False,
        "score": "sum of full candidate token log probabilities",
        "decoder_rule": "argmax of two candidate log probabilities",
        "controls": ["no_patch", "opposite_label_donor"],
        "seed": args.seed, "n_shards": args.n_shards, "n_examples": len(rows),
        "label_counts": dict(Counter(row["label"] for row in rows)),
        "code_sha256": sha256(Path(__file__)),
    })
    print(f"Prepared {len(rows)} HOVER dev rows in {args.n_shards} shards", flush=True)


if __name__ == "__main__":
    main()
