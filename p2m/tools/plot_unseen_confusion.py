from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np


matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402


CONDITION_ORDER = ("other", "oracle_history", "observer_b5")
CONDITION_TITLES = {
    "other": "(a) Other",
    "oracle_history": "(b) Oracle History",
    "observer_b5": "(c) Observer B5",
}
LABEL_ABBREVIATIONS = {
    "neutral": "Neu",
    "joy": "Joy",
    "surprise": "Sur",
    "anger": "Ang",
    "sadness": "Sad",
    "disgust": "Dis",
    "fear": "Fea",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _as_confusion_matrix(value: Any, *, condition: str, num_labels: int) -> np.ndarray:
    matrix = np.asarray(value)
    expected_shape = (num_labels, num_labels)
    if matrix.shape != expected_shape:
        raise ValueError(
            f"{condition!r} confusion matrix has shape {matrix.shape}; "
            f"expected {expected_shape}"
        )
    if not np.issubdtype(matrix.dtype, np.number) or not np.isfinite(matrix).all():
        raise ValueError(f"{condition!r} confusion matrix must contain finite numbers")
    if np.any(matrix < 0) or np.any(matrix != np.floor(matrix)):
        raise ValueError(f"{condition!r} confusion matrix must contain non-negative integers")
    return matrix.astype(np.int64)


def build_source_payload(results_path: Path, scope: str) -> dict[str, Any]:
    """Load, validate, and normalize the three ensemble confusion matrices."""

    results_path = results_path.expanduser().resolve()
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    labels = payload.get("emotion_labels")
    if not isinstance(labels, list) or not labels or not all(
        isinstance(label, str) and label for label in labels
    ):
        raise ValueError("emotion_labels must be a non-empty list of strings")
    if len(set(labels)) != len(labels):
        raise ValueError("emotion_labels must be unique")

    ensemble = payload.get("ensemble", {})
    if scope not in ensemble:
        available = ", ".join(sorted(ensemble)) or "<none>"
        raise ValueError(f"Unknown ensemble scope {scope!r}; available scopes: {available}")
    scope_results = ensemble[scope]
    source_conditions: dict[str, dict[str, Any]] = {}
    for condition in CONDITION_ORDER:
        if condition not in scope_results:
            raise ValueError(f"Scope {scope!r} is missing condition {condition!r}")
        record = scope_results[condition]
        matrix = _as_confusion_matrix(
            record.get("confusion_matrix"),
            condition=condition,
            num_labels=len(labels),
        )
        row_support = matrix.sum(axis=1)
        num_samples = int(record.get("num_samples", -1))
        if int(matrix.sum()) != num_samples:
            raise ValueError(
                f"{condition!r} matrix sums to {int(matrix.sum())}, "
                f"but num_samples is {num_samples}"
            )
        per_class = record.get("per_class")
        if not isinstance(per_class, list) or len(per_class) != len(labels):
            raise ValueError(
                f"{condition!r} per_class must contain one record per emotion label"
            )
        reported_support = np.asarray(
            [entry.get("support", -1) for entry in per_class], dtype=np.int64
        )
        if not np.array_equal(row_support, reported_support):
            raise ValueError(
                f"{condition!r} matrix row totals do not match per_class support"
            )
        normalized = np.divide(
            matrix,
            row_support[:, None],
            out=np.zeros(matrix.shape, dtype=np.float64),
            where=row_support[:, None] != 0,
        )
        source_conditions[condition] = {
            "title": CONDITION_TITLES[condition],
            "num_samples": num_samples,
            "accuracy": float(record["accuracy"]),
            "weighted_f1": float(record["weighted_f1"]),
            "row_support": row_support.tolist(),
            "confusion_matrix": matrix.tolist(),
            "row_normalized": normalized.tolist(),
        }

    return {
        "schema_version": 1,
        "description": (
            "Three-condition ensemble confusion matrices used for the MELD "
            "unseen-speaker analysis figure. Colors are row-normalized; cell "
            "annotations are raw counts."
        ),
        "results_json": str(results_path),
        "results_json_sha256": sha256_file(results_path),
        "scope": scope,
        "emotion_labels": labels,
        "condition_order": list(CONDITION_ORDER),
        "conditions": source_conditions,
    }


def write_source_files(
    source: dict[str, Any], json_path: Path, csv_path: Path
) -> None:
    json_path = json_path.expanduser().resolve()
    csv_path = csv_path.expanduser().resolve()
    json_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(source, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    labels = source["emotion_labels"]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = (
            "condition",
            "condition_title",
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
        for condition in source["condition_order"]:
            record = source["conditions"][condition]
            for true_index, true_label in enumerate(labels):
                for predicted_index, predicted_label in enumerate(labels):
                    writer.writerow(
                        {
                            "condition": condition,
                            "condition_title": record["title"],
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


def verify_source_files(
    source: dict[str, Any], json_path: Path, csv_path: Path
) -> None:
    """Round-trip both exports and require exact raw matrices."""

    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    if loaded != source:
        raise RuntimeError("Exported JSON does not round-trip to the in-memory source")

    labels = source["emotion_labels"]
    reconstructed = {
        condition: np.zeros((len(labels), len(labels)), dtype=np.int64)
        for condition in source["condition_order"]
    }
    seen: set[tuple[str, int, int]] = set()
    with csv_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            condition = row["condition"]
            true_index = int(row["true_index"])
            predicted_index = int(row["predicted_index"])
            key = (condition, true_index, predicted_index)
            if key in seen:
                raise RuntimeError(f"Duplicate confusion-matrix CSV cell: {key}")
            seen.add(key)
            reconstructed[condition][true_index, predicted_index] = int(row["count"])
            expected_normalized = source["conditions"][condition]["row_normalized"][
                true_index
            ][predicted_index]
            if not np.isclose(
                float(row["row_normalized"]), expected_normalized, atol=1e-12, rtol=1e-10
            ):
                raise RuntimeError(f"Normalized CSV value differs at {key}")

    expected_cells = len(source["condition_order"]) * len(labels) ** 2
    if len(seen) != expected_cells:
        raise RuntimeError(
            f"Exported CSV contains {len(seen)} cells; expected {expected_cells}"
        )
    for condition, matrix in reconstructed.items():
        expected = np.asarray(
            source["conditions"][condition]["confusion_matrix"], dtype=np.int64
        )
        if not np.array_equal(matrix, expected):
            raise RuntimeError(f"Exported CSV matrix differs for {condition!r}")


def render_figure(
    source: dict[str, Any], eps_path: Path, png_path: Path, *, dpi: int = 600
) -> None:
    eps_path = eps_path.expanduser().resolve()
    png_path = png_path.expanduser().resolve()
    eps_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.parent.mkdir(parents=True, exist_ok=True)

    labels = source["emotion_labels"]
    tick_labels = [LABEL_ABBREVIATIONS.get(label.lower(), label[:3].title()) for label in labels]
    cmap = plt.get_cmap("Blues")
    norm = Normalize(vmin=0.0, vmax=1.0)
    with plt.rc_context(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif"],
            "font.size": 7.0,
            "axes.linewidth": 0.55,
            "xtick.major.width": 0.45,
            "ytick.major.width": 0.45,
            "ps.fonttype": 42,
            "pdf.fonttype": 42,
            "savefig.facecolor": "white",
            "savefig.edgecolor": "white",
        }
    ):
        figure = plt.figure(figsize=(7.16, 2.42), facecolor="white")
        grid = figure.add_gridspec(
            1,
            4,
            width_ratios=(1.0, 1.0, 1.0, 0.045),
            left=0.075,
            right=0.955,
            bottom=0.235,
            top=0.875,
            wspace=0.31,
        )
        axes = [figure.add_subplot(grid[0, index]) for index in range(3)]
        color_axis = figure.add_subplot(grid[0, 3])

        coordinates = np.arange(len(labels) + 1)
        for panel_index, (axis, condition) in enumerate(
            zip(axes, source["condition_order"])
        ):
            record = source["conditions"][condition]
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
                linewidth=0.38,
                antialiased=True,
                alpha=1.0,
            )
            axis.set_xlim(0, len(labels))
            axis.set_ylim(len(labels), 0)
            axis.set_aspect("equal")
            axis.set_xticks(np.arange(len(labels)) + 0.5, tick_labels)
            axis.set_yticks(np.arange(len(labels)) + 0.5)
            axis.tick_params(axis="x", labelsize=6.0, length=0, pad=1.5)
            axis.tick_params(axis="y", labelsize=6.0, length=0, pad=1.5)
            if panel_index == 0:
                axis.set_yticklabels(tick_labels)
            else:
                axis.set_yticklabels([])
            axis.set_title(record["title"], fontsize=7.7, pad=3.0)
            for row_index in range(len(labels)):
                for column_index in range(len(labels)):
                    value = normalized[row_index, column_index]
                    axis.text(
                        column_index + 0.5,
                        row_index + 0.5,
                        str(raw[row_index, column_index]),
                        ha="center",
                        va="center",
                        color="white" if value >= 0.50 else "black",
                        fontsize=5.25,
                    )

        # Draw the color scale as vector rectangles.  Matplotlib's Colorbar
        # intentionally rasterizes long gradients in PostScript; the manual
        # mesh keeps the complete EPS (including its color scale) vector-based.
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
            alpha=1.0,
        )
        color_axis.set_xlim(0.0, 1.0)
        color_axis.set_ylim(0.0, 1.0)
        color_axis.set_xticks([])
        color_axis.set_yticks((0.0, 0.5, 1.0))
        color_axis.yaxis.tick_right()
        color_axis.yaxis.set_label_position("right")
        color_axis.tick_params(axis="y", labelsize=5.8, length=2.0, pad=1.5)
        color_axis.set_ylabel(
            "Row-normalized proportion", fontsize=6.2, labelpad=2.0
        )
        for spine in color_axis.spines.values():
            spine.set_linewidth(0.45)
        figure.supxlabel("Predicted label", fontsize=7.2, y=0.035)
        figure.supylabel("True label", fontsize=7.2, x=0.012)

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

    for path in (eps_path, png_path):
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Figure output was not created: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Render the Other / Oracle History / Observer B5 ensemble confusion "
            "matrices from an unseen-speaker result JSON."
        )
    )
    parser.add_argument("--results-json", type=Path, required=True)
    parser.add_argument("--scope", default="unseen_utterances")
    parser.add_argument("--output-eps", type=Path, required=True)
    parser.add_argument("--output-png", type=Path, required=True)
    parser.add_argument(
        "--output-json",
        type=Path,
        help="Numeric source JSON (default: OUTPUT_PNG with a .json suffix)",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        help="Tidy numeric source CSV (default: OUTPUT_PNG with a .csv suffix)",
    )
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args()
    if args.dpi < 72:
        parser.error("--dpi must be at least 72")

    png_path = args.output_png.expanduser().resolve()
    json_path = (
        args.output_json.expanduser().resolve()
        if args.output_json is not None
        else png_path.with_suffix(".json")
    )
    csv_path = (
        args.output_csv.expanduser().resolve()
        if args.output_csv is not None
        else png_path.with_suffix(".csv")
    )
    source = build_source_payload(args.results_json, args.scope)
    write_source_files(source, json_path, csv_path)
    verify_source_files(source, json_path, csv_path)
    render_figure(source, args.output_eps, png_path, dpi=args.dpi)

    outputs = {
        "scope": args.scope,
        "results_json_sha256": source["results_json_sha256"],
        "matrix_source_verified": True,
        "outputs": {
            name: {"path": str(path), "sha256": sha256_file(path)}
            for name, path in {
                "eps": args.output_eps.expanduser().resolve(),
                "png": png_path,
                "json": json_path,
                "csv": csv_path,
            }.items()
        },
    }
    print(json.dumps(outputs, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
