#!/usr/bin/env python3
"""Find converted HoVer rows whose supporting-fact sentence index is invalid."""

import argparse
import json
import sqlite3
from pathlib import Path

from crestfc.hover_relation_usability import load_pages


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="outputs/hover_relation_layers_no_anchor")
    parser.add_argument("--corpus-db", default="data/HOVER/corpus/hotpotqa_corpus.db")
    args = parser.parse_args()
    run = Path(args.run_dir)
    for split in ("train", "dev"):
        raw = json.loads(Path(f"data/HOVER/data/raw/hover_{split}_release_v1.1.json").read_text())
        converted = json.loads(Path(f"data/HOVER/data/converted_data/{split}.json").read_text())
        if len(raw) != len(converted) or any(a["uid"] != b["id"] for a, b in zip(raw, converted)):
            raise ValueError(f"Raw/converted {split} rows differ")
        titles = {title for row in raw for title, _ in row["supporting_facts"]}
        with sqlite3.connect(f"file:{args.corpus_db}?mode=ro", uri=True) as connection:
            pages, fallback_count = load_pages(connection, titles)
        lines = {title: text.splitlines() for title, text in pages.items()}
        bad = []
        for index, row in enumerate(raw):
            for title, sentence_index in row["supporting_facts"]:
                sentences = lines[title]
                if (not isinstance(sentence_index, int) or sentence_index < 0
                        or sentence_index >= len(sentences)
                        or not sentences[sentence_index].strip()):
                    bad.append([index, row["uid"], row["label"], title,
                                sentence_index, len(sentences)])
                    break
        destination = run / "data" / f"{split}_evidence_audit.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps({"split": split, "raw_n": len(raw),
                                           "invalid_evidence_rows": len(bad),
                                           "fallback_title_count": fallback_count,
                                           "bad_rows": bad}, indent=2, ensure_ascii=False) + "\n")
        print(f"{split}: {len(bad)} rows with invalid sentence indexes", flush=True)


if __name__ == "__main__":
    main()
