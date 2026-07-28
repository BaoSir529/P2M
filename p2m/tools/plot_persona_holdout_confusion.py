from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from p2m.tools.plot_unseen_confusion import (
    render_figure,
    sha256_file,
    verify_source_files,
    write_source_files,
)


CONDITIONS = ("other", "train_history", "human_b5")
TITLES = {
    "other": "(a) Other",
    "train_history": "(b) Train History",
    "human_b5": "(c) Human B5",
}


def build_source(results_path: Path, scope: str) -> dict:
    results_path = results_path.expanduser().resolve()
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    labels = payload["emotion_labels"]
    ensemble = payload["combined"]["ensemble"][scope]
    conditions = {}
    for condition in CONDITIONS:
        record = ensemble[condition]
        matrix = np.asarray(record["confusion_matrix"], dtype=np.int64)
        if matrix.shape != (len(labels), len(labels)) or np.any(matrix < 0):
            raise ValueError(f"Invalid confusion matrix for {condition}")
        support = matrix.sum(axis=1)
        if int(matrix.sum()) != int(record["num_samples"]):
            raise ValueError(f"Confusion matrix total differs for {condition}")
        normalized = np.divide(
            matrix,
            support[:, None],
            out=np.zeros_like(matrix, dtype=np.float64),
            where=support[:, None] != 0,
        )
        conditions[condition] = {
            "title": TITLES[condition],
            "num_samples": int(record["num_samples"]),
            "accuracy": float(record["accuracy"]),
            "weighted_f1": float(record["weighted_f1"]),
            "row_support": support.tolist(),
            "confusion_matrix": matrix.tolist(),
            "row_normalized": normalized.tolist(),
        }
    return {
        "schema_version": 1,
        "description": (
            "Composite MELD Persona-holdout confusion matrices. Main-character "
            "rows use each character's own holdout model; non-main rows average "
            "the six holdout models. Colors are row-normalized and annotations "
            "are raw counts."
        ),
        "results_json": str(results_path),
        "results_json_sha256": sha256_file(results_path),
        "scope": scope,
        "emotion_labels": labels,
        "condition_order": list(CONDITIONS),
        "conditions": conditions,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-json", required=True, type=Path)
    parser.add_argument(
        "--scope", choices=("main_characters", "full_test"), default="full_test"
    )
    parser.add_argument(
        "--output-prefix",
        type=Path,
        default=Path("experiments/persona_holdout/full_test_confusion"),
    )
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()
    prefix = args.output_prefix.expanduser().resolve()
    source = build_source(args.results_json, args.scope)
    json_path = prefix.with_suffix(".json")
    csv_path = prefix.with_suffix(".csv")
    eps_path = prefix.with_suffix(".eps")
    png_path = prefix.with_suffix(".png")
    write_source_files(source, json_path, csv_path)
    verify_source_files(source, json_path, csv_path)
    render_figure(source, eps_path, png_path, dpi=args.dpi)
    print(
        json.dumps(
            {
                "scope": args.scope,
                "source_verified": True,
                "png": str(png_path),
                "eps": str(eps_path),
                "json": str(json_path),
                "csv": str(csv_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
