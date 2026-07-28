from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np


matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402

from p2m.data.persona_questionnaire import PERSONA_ROSTER
from p2m.tools.plot_unseen_confusion import (
    LABEL_ABBREVIATIONS,
    _as_confusion_matrix,
    sha256_file,
)


CONDITIONS = ("other", "train_history", "human_b5")
CONDITION_TITLES = {
    "other": "Other",
    "train_history": "Train History",
    "human_b5": "Human B5",
}
PANEL_LABELS = ("a", "b", "c", "d", "e", "f")


def build_source(results_path: Path) -> dict:
    results_path = results_path.expanduser().resolve()
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    labels = payload.get("emotion_labels")
    if not isinstance(labels, list) or not labels or len(set(labels)) != len(labels):
        raise ValueError("emotion_labels must be a non-empty unique list")

    expected_speakers = tuple(PERSONA_ROSTER["meld"])
    if tuple(payload.get("speakers", ())) != expected_speakers:
        raise ValueError(
            f"Expected speaker order {expected_speakers}, got {payload.get('speakers')}"
        )

    speakers = {}
    for speaker in expected_speakers:
        speaker_result = payload["per_speaker"][speaker]
        expected_samples = int(speaker_result["num_target_utterances"])
        conditions = {}
        for condition in CONDITIONS:
            record = speaker_result["ensemble_target"][condition]
            matrix = _as_confusion_matrix(
                record["confusion_matrix"],
                condition=f"{speaker}/{condition}",
                num_labels=len(labels),
            )
            if int(matrix.sum()) != expected_samples:
                raise ValueError(
                    f"{speaker}/{condition} sums to {int(matrix.sum())}; "
                    f"expected {expected_samples}"
                )
            if int(record["num_samples"]) != expected_samples:
                raise ValueError(
                    f"{speaker}/{condition} reports {record['num_samples']} samples; "
                    f"expected {expected_samples}"
                )
            support = matrix.sum(axis=1)
            normalized = np.divide(
                matrix,
                support[:, None],
                out=np.zeros(matrix.shape, dtype=np.float64),
                where=support[:, None] != 0,
            )
            conditions[condition] = {
                "title": CONDITION_TITLES[condition],
                "num_samples": expected_samples,
                "accuracy": float(record["accuracy"]),
                "weighted_f1": float(record["weighted_f1"]),
                "row_support": support.tolist(),
                "confusion_matrix": matrix.tolist(),
                "row_normalized": normalized.tolist(),
            }
        speakers[speaker] = {
            "display_name": speaker.title(),
            "num_target_utterances": expected_samples,
            "conditions": conditions,
        }

    return {
        "schema_version": 1,
        "description": (
            "MELD six-character Persona-holdout five-seed probability-ensemble "
            "confusion matrices. Colors are row-normalized; annotations are raw counts."
        ),
        "results_json": str(results_path),
        "results_json_sha256": sha256_file(results_path),
        "emotion_labels": labels,
        "speaker_order": list(expected_speakers),
        "condition_order": list(CONDITIONS),
        "speakers": speakers,
    }


def write_source_files(source: dict, json_path: Path, csv_path: Path) -> None:
    json_path = json_path.expanduser().resolve()
    csv_path = csv_path.expanduser().resolve()
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(source, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = (
            "speaker",
            "condition",
            "true_index",
            "true_label",
            "predicted_index",
            "predicted_label",
            "count",
            "true_support",
            "row_normalized",
        )
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        labels = source["emotion_labels"]
        for speaker in source["speaker_order"]:
            for condition in source["condition_order"]:
                record = source["speakers"][speaker]["conditions"][condition]
                for true_index, true_label in enumerate(labels):
                    for predicted_index, predicted_label in enumerate(labels):
                        writer.writerow(
                            {
                                "speaker": speaker,
                                "condition": condition,
                                "true_index": true_index,
                                "true_label": true_label,
                                "predicted_index": predicted_index,
                                "predicted_label": predicted_label,
                                "count": record["confusion_matrix"][true_index][
                                    predicted_index
                                ],
                                "true_support": record["row_support"][true_index],
                                "row_normalized": format(
                                    record["row_normalized"][true_index][predicted_index],
                                    ".12g",
                                ),
                            }
                        )


def verify_source_files(source: dict, json_path: Path, csv_path: Path) -> None:
    if json.loads(json_path.read_text(encoding="utf-8")) != source:
        raise RuntimeError("Exported JSON does not match the in-memory source")
    labels = source["emotion_labels"]
    reconstructed = {
        (speaker, condition): np.zeros((len(labels), len(labels)), dtype=np.int64)
        for speaker in source["speaker_order"]
        for condition in source["condition_order"]
    }
    seen = set()
    with csv_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (
                row["speaker"],
                row["condition"],
                int(row["true_index"]),
                int(row["predicted_index"]),
            )
            if key in seen:
                raise RuntimeError(f"Duplicate CSV cell: {key}")
            seen.add(key)
            reconstructed[key[:2]][key[2], key[3]] = int(row["count"])
    expected_cells = (
        len(source["speaker_order"])
        * len(source["condition_order"])
        * len(labels) ** 2
    )
    if len(seen) != expected_cells:
        raise RuntimeError(f"CSV has {len(seen)} cells; expected {expected_cells}")
    for (speaker, condition), matrix in reconstructed.items():
        expected = np.asarray(
            source["speakers"][speaker]["conditions"][condition][
                "confusion_matrix"
            ],
            dtype=np.int64,
        )
        if not np.array_equal(matrix, expected):
            raise RuntimeError(f"CSV matrix differs for {speaker}/{condition}")


def render_figure(
    source: dict,
    eps_path: Path,
    png_path: Path,
    *,
    dpi: int = 400,
    compact_paper: bool = False,
) -> None:
    eps_path = eps_path.expanduser().resolve()
    png_path = png_path.expanduser().resolve()
    eps_path.parent.mkdir(parents=True, exist_ok=True)
    labels = source["emotion_labels"]
    tick_labels = [
        LABEL_ABBREVIATIONS.get(label.lower(), label[:3].title()) for label in labels
    ]
    cmap = plt.get_cmap("Blues")
    norm = Normalize(vmin=0.0, vmax=1.0)
    with plt.rc_context(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif"],
            "font.size": 6.5,
            "axes.linewidth": 0.5,
            "xtick.major.width": 0.4,
            "ytick.major.width": 0.4,
            "ps.fonttype": 42,
            "pdf.fonttype": 42,
            "savefig.facecolor": "white",
            "savefig.edgecolor": "white",
        }
    ):
        if compact_paper:
            figure = plt.figure(figsize=(180.0 / 25.4, 80.0 / 25.4), facecolor="white")
            outer = figure.add_gridspec(
                2,
                4,
                width_ratios=(1.0, 1.0, 1.0, 0.025),
                left=0.052,
                right=0.955,
                bottom=0.12,
                top=0.90,
                wspace=0.10,
                hspace=0.30,
            )
            colorbar_slot = outer[:, 3]
        else:
            figure = plt.figure(figsize=(17.8, 6.2), facecolor="white")
            outer = figure.add_gridspec(
                2,
                4,
                width_ratios=(1.0, 1.0, 1.0, 0.025),
                left=0.045,
                right=0.965,
                bottom=0.085,
                top=0.925,
                wspace=0.17,
                hspace=0.28,
            )
            colorbar_slot = outer[:, 3]
        coordinates = np.arange(len(labels) + 1)
        all_axes = []
        for speaker_index, speaker in enumerate(source["speaker_order"]):
            row, column = divmod(speaker_index, 3)
            inner = outer[row, column].subgridspec(
                1, 3, wspace=0.025 if compact_paper else 0.08
            )
            group_axes = []
            speaker_record = source["speakers"][speaker]
            for condition_index, condition in enumerate(source["condition_order"]):
                axis = figure.add_subplot(inner[0, condition_index])
                group_axes.append(axis)
                all_axes.append(axis)
                record = speaker_record["conditions"][condition]
                normalized = np.asarray(record["row_normalized"], dtype=np.float64)
                raw = np.asarray(record["confusion_matrix"], dtype=np.int64)
                axis.pcolormesh(
                    coordinates,
                    coordinates,
                    normalized,
                    cmap=cmap,
                    norm=norm,
                    shading="flat",
                    edgecolors="white",
                    linewidth=0.28,
                    antialiased=True,
                )
                axis.set_xlim(0, len(labels))
                axis.set_ylim(len(labels), 0)
                axis.set_aspect("auto" if compact_paper else "equal")
                axis.set_xticks(np.arange(len(labels)) + 0.5, tick_labels)
                axis.set_yticks(np.arange(len(labels)) + 0.5)
                axis.tick_params(
                    axis="x",
                    labelsize=3.2 if compact_paper else 4.6,
                    length=0,
                    pad=0.6 if compact_paper else 1.0,
                )
                axis.tick_params(
                    axis="y",
                    labelsize=4.0 if compact_paper else 4.6,
                    length=0,
                    pad=0.8 if compact_paper else 1.0,
                )
                if condition_index == 0:
                    axis.set_yticklabels(tick_labels)
                else:
                    axis.set_yticklabels([])
                axis.set_title(
                    record["title"], fontsize=5.0 if compact_paper else 6.0, pad=1.0
                )
                for true_index in range(len(labels)):
                    for predicted_index in range(len(labels)):
                        value = normalized[true_index, predicted_index]
                        axis.text(
                            predicted_index + 0.5,
                            true_index + 0.5,
                            str(raw[true_index, predicted_index]),
                            ha="center",
                            va="center",
                            color="white" if value >= 0.50 else "black",
                            fontsize=2.7 if compact_paper else 3.7,
                        )
            left = group_axes[0].get_position().x0
            right = group_axes[-1].get_position().x1
            top = max(axis.get_position().y1 for axis in group_axes)
            figure.text(
                (left + right) / 2.0,
                top + (0.020 if compact_paper else 0.032),
                f"({PANEL_LABELS[speaker_index]}) "
                f"{speaker_record['display_name']} "
                f"(n={speaker_record['num_target_utterances']})",
                ha="center",
                va="bottom",
                fontsize=6.3 if compact_paper else 8.8,
                fontweight="bold",
            )

        color_axis = figure.add_subplot(colorbar_slot)
        color_edges = np.linspace(0.0, 1.0, 65)
        color_centers = (color_edges[:-1] + color_edges[1:]) / 2.0
        color_axis.pcolormesh(
            np.asarray([0.0, 1.0]),
            color_edges,
            color_centers[:, None],
            cmap=cmap,
            norm=norm,
            shading="flat",
            edgecolors="face",
            linewidth=0.0,
            antialiased=False,
        )
        color_axis.set_xlim(0.0, 1.0)
        color_axis.set_ylim(0.0, 1.0)
        color_axis.set_xticks([])
        color_axis.set_yticks((0.0, 0.5, 1.0))
        color_axis.yaxis.tick_right()
        color_axis.yaxis.set_label_position("right")
        color_axis.tick_params(
            axis="y", labelsize=4.5 if compact_paper else 6.0, length=2.0, pad=1.5
        )
        color_axis.set_ylabel(
            "Row-normalized proportion",
            fontsize=5.2 if compact_paper else 7.0,
            labelpad=2.0 if compact_paper else 3.0,
        )
        for spine in color_axis.spines.values():
            spine.set_linewidth(0.45)
        figure.supxlabel(
            "Predicted label", fontsize=6.3 if compact_paper else 8.0,
            y=0.025 if compact_paper else 0.015,
        )
        figure.supylabel(
            "True label", fontsize=6.3 if compact_paper else 8.0,
            x=0.012,
        )

        figure.savefig(
            eps_path,
            format="eps",
            dpi=dpi,
            facecolor="white",
            edgecolor="white",
            transparent=False,
        )
        figure.savefig(
            png_path,
            format="png",
            dpi=dpi,
            facecolor="white",
            edgecolor="white",
            transparent=False,
        )
        plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot 2x3 MELD character groups, each containing three Persona conditions."
    )
    parser.add_argument("--results-json", required=True, type=Path)
    parser.add_argument("--output-prefix", required=True, type=Path)
    parser.add_argument("--dpi", type=int, default=400)
    args = parser.parse_args()
    prefix = args.output_prefix.expanduser().resolve()
    source = build_source(args.results_json)
    json_path = prefix.with_suffix(".json")
    csv_path = prefix.with_suffix(".csv")
    png_path = prefix.with_suffix(".png")
    eps_path = prefix.with_suffix(".eps")
    write_source_files(source, json_path, csv_path)
    verify_source_files(source, json_path, csv_path)
    render_figure(source, eps_path, png_path, dpi=args.dpi)
    print(
        json.dumps(
            {
                "source_verified": True,
                "speakers": source["speaker_order"],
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
