#!/usr/bin/env python3
"""Choose a HoVer decoder prompt using train examples only."""

import argparse
import json
import random
import sqlite3
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from crestfc.fever_relation_usability import score_batch
from crestfc.hover_relation_usability import load_pages
from crestfc.modeling import load_model


VARIANTS = {
    "raw_chinese": ("plain", "请问现有evidence是SUPPORTED claim还是NOT_SUPPORTED claim",
                    (" SUPPORTED", " NOT_SUPPORTED")),
    "english_answer": ("plain", "Does the evidence support the claim? Answer exactly SUPPORTED or NOT_SUPPORTED.\nAnswer:",
                       (" SUPPORTED", " NOT_SUPPORTED")),
    "english_chat": ("chat", "Does the evidence support the claim? Answer with only SUPPORTED or NOT_SUPPORTED.",
                     ("SUPPORTED", "NOT_SUPPORTED")),
    "chinese_answer": ("plain", "请根据证据判断该陈述是否得到支持。只回答 SUPPORTED 或 NOT_SUPPORTED。\n答案：",
                       (" SUPPORTED", " NOT_SUPPORTED")),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="outputs/hover_relation_usability")
    parser.add_argument("--train", default="data/HOVER/data/raw/hover_train_release_v1.1.json")
    parser.add_argument("--per-label", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run = Path(args.run_dir)
    model_path = json.loads((run / "manifest.json").read_text())["model"]
    raw = json.loads(Path(args.train).read_text(encoding="utf-8"))
    rng = random.Random(args.seed)
    picked = []
    for label in ("SUPPORTED", "NOT_SUPPORTED"):
        options = [row for row in raw if row["label"] == label]
        rng.shuffle(options)
        picked.extend(options[:args.per_label])
    titles = {title for row in picked for title, _ in row["supporting_facts"]}
    with sqlite3.connect("data/HOVER/corpus/hotpotqa_corpus.db") as connection:
        pages, _ = load_pages(connection, titles)
    examples = []
    for row in picked:
        evidence = []
        for title, index in row["supporting_facts"]:
            lines = pages[title].splitlines()
            if index < 0 or index >= len(lines) or not lines[index].strip():
                break
            evidence.append(lines[index].strip())
        else:
            examples.append((row["claim"], " ".join(evidence), row["label"], row["uid"]))
    if len({row[2] for row in examples}) != 2:
        raise ValueError("Train prompt pilot must contain both labels")

    model, tokenizer = load_model(model_path, dtype="bfloat16", device="cuda:0")
    model.eval()
    results = {}
    for name, (mode, question, candidate_text) in VARIANTS.items():
        candidates = [tokenizer(text, add_special_tokens=False).input_ids for text in candidate_text]
        gold, predicted, margins = [], [], []
        for claim, evidence, label, _ in examples:
            content = f"Claim: {claim}\nEvidence: {evidence}\nRelation:\n{question}"
            if mode == "chat":
                ids = tokenizer.apply_chat_template([{"role": "user", "content": content}],
                                                    tokenize=True, add_generation_prompt=True)
            else:
                ids = tokenizer(content, add_special_tokens=False).input_ids
            scores = score_batch(model, ids, candidates)[0]
            gold.append(label)
            predicted.append(("SUPPORTED", "NOT_SUPPORTED")[int(np.argmax(scores))])
            margins.append(float(scores[0] - scores[1]))
        results[name] = {
            "accuracy": accuracy_score(gold, predicted),
            "macro_f1": f1_score(gold, predicted, average="macro"),
            "auc": roc_auc_score([label == "SUPPORTED" for label in gold], margins),
            "pred_supported": predicted.count("SUPPORTED"),
            "n": len(gold), "mode": mode, "question": question,
            "candidates": candidate_text,
        }
        print(name, results[name], flush=True)
    report = {
        "source": f"HoVer train {args.per_label} per label sampled seed {args.seed}; valid oracle evidence only",
        "sample_ids": [row[3] for row in examples],
        "variants": results,
    }
    (run / "prompt_pilot_train.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
