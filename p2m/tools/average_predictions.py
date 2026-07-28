from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def read(path: str) -> dict[str, dict]:
    with Path(path).open(encoding="utf-8") as handle:
        values = [json.loads(line) for line in handle]
    return {value["sample_id"]: value for value in values}


def main() -> None:
    parser = argparse.ArgumentParser(description="Average prediction probabilities")
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    members = [read(path) for path in args.inputs]
    sample_ids = sorted(members[0])
    if any(set(member) != set(sample_ids) for member in members[1:]):
        raise ValueError("Prediction files have different sample IDs")
    labels = np.asarray([members[0][key]["target"] for key in sample_ids])
    for member in members[1:]:
        if any(member[key]["target"] != label for key, label in zip(sample_ids, labels)):
            raise ValueError("Prediction files have different targets")
    probabilities = np.mean(
        [
            np.asarray([member[key]["probabilities"] for key in sample_ids])
            for member in members
        ],
        axis=0,
    )
    predictions = probabilities.argmax(axis=1)
    num_classes = probabilities.shape[1]
    metrics = {
        "members": [str(Path(path).resolve()) for path in args.inputs],
        "accuracy": float(accuracy_score(labels, predictions)),
        "weighted_f1": float(f1_score(labels, predictions, average="weighted")),
        "macro_f1": float(f1_score(labels, predictions, average="macro")),
        "per_class_f1": f1_score(
            labels, predictions, average=None, labels=np.arange(num_classes)
        ).tolist(),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for sample_id, target, prediction, values in zip(
            sample_ids, labels, predictions, probabilities
        ):
            handle.write(
                json.dumps(
                    {
                        "sample_id": sample_id,
                        "target": int(target),
                        "prediction": int(prediction),
                        "probabilities": values.tolist(),
                    }
                )
                + "\n"
            )
    output.with_suffix(".metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
