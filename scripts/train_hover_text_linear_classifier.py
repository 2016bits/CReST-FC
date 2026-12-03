#!/usr/bin/env python3
"""Train a TF-IDF linear classifier on HOVER claim/evidence text."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


ROOT = Path(__file__).resolve().parents[1]
LABELS = ("NOT_SUPPORTED", "SUPPORTED")
TEMPLATE = "Claim: {claim}\nEvidence: {evidence}"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_rows(path):
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError(f"Expected a JSON array: {path}")
    for index, row in enumerate(rows):
        if row.get("label") not in LABELS:
            raise ValueError(f"Unexpected label at {path}:{index}: {row.get('label')}")
        if not isinstance(row.get("claim"), str) or not isinstance(row.get("evidence"), str):
            raise ValueError(f"Missing text at {path}:{index}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=ROOT / "data/HOVER/data/converted_data/train.json")
    parser.add_argument("--dev", type=Path, default=ROOT / "data/HOVER/data/converted_data/dev.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/hover_text_linear_classifier")
    args = parser.parse_args()

    train = read_rows(args.train)
    dev = read_rows(args.dev)
    render = lambda row: TEMPLATE.format(claim=row["claim"], evidence=row["evidence"])
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), min_df=3, max_df=0.98, max_features=100_000,
        sublinear_tf=True, dtype=np.float32,
    )
    print("Fitting TF-IDF on HOVER train", flush=True)
    x_train = vectorizer.fit_transform(render(row) for row in train)
    x_dev = vectorizer.transform(render(row) for row in dev)
    y_train = np.array([LABELS.index(row["label"]) for row in train])
    y_dev = np.array([LABELS.index(row["label"]) for row in dev])

    classifier = LogisticRegression(
        C=1.0, class_weight="balanced", solver="liblinear", max_iter=1000, random_state=42,
    )
    classifier.fit(x_train, y_train)
    predicted = classifier.predict(x_dev)
    scores = classifier.predict_proba(x_dev)[:, 1]
    result = {
        "method": "TF-IDF word unigrams/bigrams + balanced logistic regression",
        "template": TEMPLATE,
        "labels": LABELS,
        "train_path": str(args.train.resolve()), "train_sha256": digest(args.train),
        "dev_path": str(args.dev.resolve()), "dev_sha256": digest(args.dev),
        "train_count": len(train), "dev_count": len(dev),
        "feature_count": x_train.shape[1], "C": 1.0,
        "converged": bool(classifier.n_iter_[0] < classifier.max_iter),
        "dev_accuracy": float(accuracy_score(y_dev, predicted)),
        "dev_macro_f1": float(f1_score(y_dev, predicted, average="macro")),
        "dev_confusion_matrix": confusion_matrix(y_dev, predicted, labels=[0, 1]).tolist(),
        "dev_classification_report": classification_report(
            y_dev, predicted, labels=[0, 1], target_names=LABELS, output_dict=True,
        ),
    }

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump({"vectorizer": vectorizer, "classifier": classifier, "template": TEMPLATE,
                 "labels": LABELS}, output / "model.joblib")
    (output / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (output / "dev_predictions.jsonl").open("w", encoding="utf-8") as stream:
        for row, label, score in zip(dev, predicted, scores):
            stream.write(json.dumps({"id": row["id"], "gold": row["label"],
                                     "predicted": LABELS[label], "support_probability": float(score)},
                                    ensure_ascii=False) + "\n")
    print(f"dev macro-F1={result['dev_macro_f1']:.4f}; accuracy={result['dev_accuracy']:.4f}; "
          f"features={result['feature_count']}; converged={result['converged']}", flush=True)


if __name__ == "__main__":
    main()
