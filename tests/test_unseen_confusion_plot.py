from __future__ import annotations

import csv
import json

import numpy as np

from p2m.tools.plot_unseen_confusion import (
    CONDITION_ORDER,
    build_source_payload,
    render_figure,
    verify_source_files,
    write_source_files,
)


def test_confusion_figure_sources_round_trip_exactly(tmp_path):
    labels = ["neutral", "joy"]
    matrices = {
        "other": [[2, 0], [1, 1]],
        "oracle_history": [[1, 1], [0, 2]],
        "observer_b5": [[2, 0], [0, 2]],
    }
    payload = {
        "emotion_labels": labels,
        "ensemble": {
            "unseen_utterances": {
                condition: {
                    "num_samples": 4,
                    "accuracy": 0.75,
                    "weighted_f1": 0.75,
                    "per_class": [
                        {"support": int(np.sum(matrix[0]))},
                        {"support": int(np.sum(matrix[1]))},
                    ],
                    "confusion_matrix": matrix,
                }
                for condition, matrix in matrices.items()
            }
        },
    }
    results_path = tmp_path / "results.json"
    results_path.write_text(json.dumps(payload), encoding="utf-8")

    source = build_source_payload(results_path, "unseen_utterances")
    assert source["condition_order"] == list(CONDITION_ORDER)
    assert source["conditions"]["other"]["row_normalized"] == [
        [1.0, 0.0],
        [0.5, 0.5],
    ]
    for condition, expected in matrices.items():
        assert source["conditions"][condition]["confusion_matrix"] == expected

    source_json = tmp_path / "figure_source.json"
    source_csv = tmp_path / "figure_source.csv"
    write_source_files(source, source_json, source_csv)
    verify_source_files(source, source_json, source_csv)

    with source_csv.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len(CONDITION_ORDER) * len(labels) ** 2
    assert sum(int(row["count"]) for row in rows) == 12

    eps_path = tmp_path / "figure.eps"
    png_path = tmp_path / "figure.png"
    render_figure(source, eps_path, png_path, dpi=100)
    assert eps_path.read_bytes().startswith(b"%!PS-Adobe")
    assert png_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
