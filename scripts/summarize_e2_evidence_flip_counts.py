"""Summarize directional label-score changes in an E2 evidence-flip run."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


MODES = {"cf_donor", "random_donor"}
FIELDS = (
    "layer", "position", "direction", "mode", "n", "score_moved_as_expected",
    "score_moved_opposite", "score_tied", "flipped_to_donor", "predicted_donor_after",
    "predicted_donor_before", "prediction_flips", "mean_supports_score_before",
    "mean_supports_score_after", "mean_supports_score_change",
    "mean_refutes_score_before", "mean_refutes_score_after",
    "mean_refutes_score_change", "mean_margin_before", "mean_margin_after",
    "mean_margin_change", "mean_margin_change_toward_donor",
)


def summarize(path: Path) -> list[dict]:
    groups = defaultdict(list)
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row["mode"] in MODES:
                key = (row["layer"], row["position"], row["intervention_direction"], row["mode"])
                groups[key].append(row)

    output = []
    for (layer, position, direction, mode), rows in sorted(groups.items()):
        if len({row["pair_id"] for row in rows}) != len(rows):
            raise ValueError(f"Duplicate pair in {layer}, {position}, {direction}, {mode}")

        def count(predicate):
            return sum(bool(predicate(row)) for row in rows)

        def mean(field):
            return sum(float(row[field]) for row in rows) / len(rows)

        before_s = mean("clean_supports_logprob")
        after_s = mean("patched_supports_logprob")
        before_r = mean("clean_refutes_logprob")
        after_r = mean("patched_refutes_logprob")
        before_margin = mean("clean_margin")
        after_margin = mean("patched_margin")
        output.append({
            "layer": layer,
            "position": position,
            "direction": direction,
            "mode": mode,
            "n": len(rows),
            "score_moved_as_expected": count(lambda row: row["correct_direction"]),
            "score_moved_opposite": count(lambda row: not row["correct_direction"] and not row["direction_tie"]),
            "score_tied": count(lambda row: row["direction_tie"]),
            "flipped_to_donor": count(lambda row: row["flipped_to_donor"]),
            "predicted_donor_after": count(lambda row: row["patched_prediction"] == row["donor_label"]),
            "predicted_donor_before": count(lambda row: row["clean_prediction"] == row["donor_label"]),
            "prediction_flips": count(lambda row: row["prediction_flipped"]),
            "mean_supports_score_before": before_s,
            "mean_supports_score_after": after_s,
            "mean_supports_score_change": after_s - before_s,
            "mean_refutes_score_before": before_r,
            "mean_refutes_score_after": after_r,
            "mean_refutes_score_change": after_r - before_r,
            "mean_margin_before": before_margin,
            "mean_margin_after": after_margin,
            "mean_margin_change": after_margin - before_margin,
            "mean_margin_change_toward_donor": mean("margin_change_toward_donor"),
        })
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    analysis = args.run / "analysis"
    rows = summarize(analysis / "causal_effects.jsonl")
    path = analysis / "directional_counts.csv"
    with path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {path}")


if __name__ == "__main__":
    main()
