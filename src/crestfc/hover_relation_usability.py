"""Prepare HoVer oracle-evidence dev rows for the frozen layer usability scan."""
from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
from collections import Counter
from pathlib import Path

from .fever_relation_layers import DEFAULT_MODEL, ROOT, read_json, read_rows, sha256, write_json, write_rows
from .fever_relation_usability import RELATION_ANCHOR_TEMPLATE, donor_indices


LABELS = ("SUPPORTED", "NOT_SUPPORTED")
DECODER_PROMPT = "请问现有evidence是SUPPORTED claim还是NOT_SUPPORTED claim"
CANDIDATE_TEXT = (" SUPPORTED", " NOT_SUPPORTED")
CHAT_QUESTION = "Does the evidence support the claim? Answer with only SUPPORTED or NOT_SUPPORTED."
CHAT_CANDIDATES = ("SUPPORTED", "NOT_SUPPORTED")
NO_ANCHOR_TEMPLATE = "Claim: {claim}\nEvidence: {evidence}"


def prepare_from_probe(args) -> None:
    """Reuse the exact HoVer E1.1 dev rows and activations for E1.2."""
    run = Path(args.run_dir)
    if (run / "manifest.json").exists():
        raise FileExistsError(f"Run already exists: {run}")
    source_run = Path(args.probe_run).resolve()
    source = read_json(source_run / "manifest.json")
    if (source.get("dataset") != "HOVER"
            or source["template"] != NO_ANCHOR_TEMPLATE
            or tuple(source["labels"]) != ("NOT_SUPPORTED", "SUPPORTED")):
        raise ValueError("Expected HoVer E1.1 activations with the no-anchor template")
    rows = read_rows(source_run / "data/dev.jsonl")
    if len(rows) != source["dev_n"] or {r["label"] for r in rows} != set(LABELS):
        raise ValueError("Probe dev data differs from the manifest")
    n_shards = source["n_shards"]
    for shard in range(n_shards):
        marker = read_json(source_run / "activations" / f"shard{shard}_complete.json")
        if marker["manifest_sha256"] != sha256(source_run / "manifest.json"):
            raise ValueError(f"Source shard {shard} manifest mismatch")
        index = read_rows(source_run / "activations" / f"dev_shard{shard}_index.jsonl")
        expected = [(i, r) for i, r in enumerate(rows) if i % n_shards == shard]
        if len(index) != len(expected) or any(
                item["row"] != i or item["id"] != row["id"] or item["label"] != row["label"]
                for item, (i, row) in zip(index, expected)):
            raise ValueError(f"Source shard {shard} dev index mismatch")
        import numpy as np
        array = np.load(source_run / "activations" / f"dev_shard{shard}.npy", mmap_mode="r")
        if array.shape != (len(expected), marker["n_layers"], marker["hidden_size"]):
            raise ValueError(f"Source shard {shard} activation shape mismatch")
    rows = [dict(row, source_row=i) for i, row in enumerate(rows)]
    for row, donor in zip(rows, donor_indices(rows, args.seed, LABELS)):
        row["donor_row"] = donor
    write_rows(run / "data/dev.jsonl", rows)
    write_json(run / "manifest.json", {
        "experiment": "HOVER_E1_2_no_anchor_aligned_v1", "dataset": "HOVER",
        "model": source["model"], "model_config_sha256": source["model_config_sha256"],
        "dev_source": source["dev_source"], "dev_source_sha256": source["dev_source_sha256"],
        "encoder_template": source["template"],
        "encoder_read_position": "final_nonpadding_token_block_output",
        "decoder_prompt": CHAT_QUESTION, "decoder_format": "chat",
        "candidate_text": CHAT_CANDIDATES, "labels": LABELS,
        "label_semantics": "SUPPORTED vs NOT_SUPPORTED; NOT_SUPPORTED need not entail refutation",
        "decoder_write_position": "final_question_token_block_output",
        "layer_indexing": "0-based transformer blocks; embedding excluded",
        "tokenizer_add_special_tokens": False,
        "score": "sum of candidate token log probabilities",
        "decoder_rule": "argmax of two candidate log probabilities",
        "controls": ["no_patch", "opposite_label_donor"],
        "activation_source_run": str(source_run),
        "activation_source_manifest_sha256": sha256(source_run / "manifest.json"),
        "row_alignment_verified": True,
        "seed": args.seed, "n_shards": n_shards, "n_examples": len(rows),
        "label_counts": dict(Counter(row["label"] for row in rows)),
        "code_sha256": sha256(Path(__file__)),
    })
    print(f"Prepared aligned HoVer E1.2: {len(rows)} dev rows, {n_shards} shards", flush=True)


def prepare_reuse(args) -> None:
    """Keep oracle evidence and encoder activations; change only decoder protocol."""
    run = Path(args.run_dir)
    if (run / "manifest.json").exists():
        raise FileExistsError(f"Run already exists: {run}")
    source_run = Path(args.reuse_from).resolve()
    source = json.loads((source_run / "manifest.json").read_text())
    if source.get("dataset") != "HOVER" or args.decoder_protocol != "english_chat":
        raise ValueError("Only a HoVer source and english_chat decoder are supported")
    for shard in range(source["n_shards"]):
        marker = json.loads((source_run / "activations" / f"shard{shard}_complete.json").read_text())
        if (marker["manifest_sha256"] != sha256(source_run / "manifest.json")
                or not (source_run / "activations" / marker["array"]).is_file()):
            raise ValueError(f"Incomplete source activation shard {shard}")
    pilot = source_run / "prompt_pilot_train.json"
    if not pilot.is_file():
        raise FileNotFoundError("Train-only prompt pilot missing")
    pilot_data = json.loads(pilot.read_text())
    chosen = pilot_data["variants"]["english_chat"]
    if chosen["question"] != CHAT_QUESTION or tuple(chosen["candidates"]) != CHAT_CANDIDATES:
        raise ValueError("Prompt pilot settings differ")
    (run / "data").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source_run / "data/dev.jsonl", run / "data/dev.jsonl")
    shutil.copyfile(source_run / "data/evidence_audit.json", run / "data/evidence_audit.json")
    manifest = dict(source)
    manifest.update({
        "experiment": "HOVER_E1_2_english_chat_decoder_v1",
        "decoder_prompt": CHAT_QUESTION,
        "decoder_format": "chat",
        "candidate_text": CHAT_CANDIDATES,
        "activation_source_run": str(source_run),
        "activation_source_manifest_sha256": sha256(source_run / "manifest.json"),
        "reference_run": str(source_run),
        "reference_manifest_sha256": sha256(source_run / "manifest.json"),
        "decoder_prompt_selected_on": "HoVer train-only direct-text pilot, 118 examples",
        "decoder_prompt_pilot_sha256": sha256(pilot),
        "code_sha256": sha256(Path(__file__)),
    })
    write_json(run / "manifest.json", manifest)
    print(f"Reusing {source['n_examples']} HoVer rows and {source['n_shards']} activation shards", flush=True)


def load_pages(connection: sqlite3.Connection, titles: set[str]) -> tuple[dict[str, str], int]:
    """Use the indexed _0 ID first, then scan once for unusual page IDs."""
    pages = {}
    for title in titles:
        row = connection.execute("SELECT original_title,text FROM documents WHERE id=?",
                                 (title + "_0",)).fetchone()
        if row and row[0] == title:
            pages[title] = row[1]
    unresolved = titles - set(pages)
    fallback_count = len(unresolved)
    if unresolved:
        for title, text in connection.execute("SELECT original_title,text FROM documents"):
            if title in unresolved:
                pages[title] = text
                unresolved.remove(title)
            if not unresolved:
                break
    if unresolved:
        raise ValueError(f"Corpus missing {len(unresolved)} required titles: {sorted(unresolved)[:5]}")
    return pages, fallback_count


def prepare(args) -> None:
    run = Path(args.run_dir)
    if (run / "manifest.json").exists():
        raise FileExistsError(f"Run already exists: {run}")
    source = Path(args.dev).resolve()
    corpus = Path(args.corpus_db).resolve()
    model = Path(args.model).resolve()
    raw = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("Expected HoVer dev JSON list")
    if {row.get("label") for row in raw} != set(LABELS):
        raise ValueError("Unexpected HoVer labels")
    required_titles = {title for row in raw for title, _ in row["supporting_facts"]}
    with sqlite3.connect(f"file:{corpus}?mode=ro", uri=True) as connection:
        pages, fallback_count = load_pages(connection, required_titles)
    lines = {title: text.splitlines() for title, text in pages.items()}
    selected, rejected = [], []
    for index, item in enumerate(raw):
        evidence, issues = [], []
        for title, sentence_index in item["supporting_facts"]:
            sentences = lines[title]
            if (not isinstance(sentence_index, int) or sentence_index < 0
                    or sentence_index >= len(sentences) or not sentences[sentence_index].strip()):
                issues.append({"title": title, "sentence_index": sentence_index,
                               "available_sentences": len(sentences)})
            else:
                evidence.append(sentences[sentence_index].strip())
        if issues:
            rejected.append({"source_row": index, "id": item["uid"],
                             "label": item["label"], "issues": issues})
            continue
        if not evidence:
            raise ValueError(f"Empty oracle evidence for {item['uid']}")
        selected.append({"source_row": index, "id": item["uid"],
                         "claim": item["claim"], "evidence": " ".join(evidence),
                         "label": item["label"], "num_hops": item["num_hops"],
                         "supporting_facts": item["supporting_facts"]})
    if args.per_label:
        import random
        rng = random.Random(args.seed)
        sampled = []
        for label in LABELS:
            options = [row for row in selected if row["label"] == label]
            rng.shuffle(options)
            sampled.extend(options[:args.per_label])
        rng.shuffle(sampled)
        selected = sampled
    if len(selected) < args.n_shards * 2 or min(Counter(row["label"] for row in selected).values()) < 2:
        raise ValueError("Too few examples for the requested shards")
    for row, donor in zip(selected, donor_indices(selected, args.seed, LABELS)):
        row["donor_row"] = donor
    write_rows(run / "data/dev.jsonl", selected)
    write_json(run / "data/evidence_audit.json", {
        "raw_n": len(raw), "selected_n": len(selected),
        "excluded_incomplete_evidence_n": len(rejected), "excluded": rejected,
        "required_titles": len(required_titles), "fallback_title_count": fallback_count,
        "evidence_source": "supporting_facts sentence indices in local HotpotQA corpus",
    })
    write_json(run / "manifest.json", {
        "experiment": "HOVER_E1_2_same_layer_transfer_v1", "dataset": "HOVER",
        "model": str(model), "model_config_sha256": sha256(model / "config.json"),
        "dev_source": str(source), "dev_source_sha256": sha256(source),
        "corpus_db": str(corpus), "corpus_db_sha256": sha256(corpus),
        "encoder_template": RELATION_ANCHOR_TEMPLATE,
        "decoder_prompt": DECODER_PROMPT, "candidate_text": CANDIDATE_TEXT,
        "labels": LABELS, "label_semantics": "SUPPORTED vs NOT_SUPPORTED (not FEVER REFUTES)",
        "encoder_read_position": "final_nonpadding_token_block_output",
        "decoder_write_position": "final_question_token_block_output",
        "layer_indexing": "0-based transformer blocks; embedding excluded",
        "tokenizer_add_special_tokens": False,
        "score": "sum of candidate token log probabilities",
        "decoder_rule": "argmax of two candidate log probabilities",
        "controls": ["no_patch", "opposite_label_donor"],
        "seed": args.seed, "per_label": args.per_label, "n_shards": args.n_shards,
        "n_examples": len(selected), "label_counts": dict(Counter(row["label"] for row in selected)),
        "excluded_incomplete_evidence_n": len(rejected),
        "code_sha256": sha256(Path(__file__)),
    })
    print(f"Prepared HoVer dev: {len(selected)} complete-evidence rows, "
          f"excluded {len(rejected)} incomplete rows", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="outputs/hover_relation_usability")
    parser.add_argument("--dev", default=str(ROOT / "data/HOVER/data/raw/hover_dev_release_v1.1.json"))
    parser.add_argument("--corpus-db", default=str(ROOT / "data/HOVER/corpus/hotpotqa_corpus.db"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--n-shards", type=int, default=6)
    parser.add_argument("--per-label", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reuse-from")
    parser.add_argument("--probe-run", help="Use completed HoVer E1.1 dev activations")
    parser.add_argument("--decoder-protocol", choices=["raw", "english_chat"], default="raw")
    args = parser.parse_args()
    if args.probe_run:
        prepare_from_probe(args)
    elif args.reuse_from:
        prepare_reuse(args)
    else:
        prepare(args)


if __name__ == "__main__":
    main()
