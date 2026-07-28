from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict


def read_predictions(path: str) -> dict[str, dict]:
    records: dict[str, dict] = {}
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            records[record["sample_id"]] = record
    return records


def group_probabilities(paths: list[str]) -> tuple[list[str], np.ndarray, np.ndarray]:
    members = [read_predictions(path) for path in paths]
    sample_ids = sorted(members[0])
    expected = set(sample_ids)
    if any(set(member) != expected for member in members[1:]):
        raise ValueError("All ensemble members must contain exactly the same sample IDs")
    labels = np.asarray([members[0][sample_id]["target"] for sample_id in sample_ids])
    probabilities = np.mean(
        [
            [member[sample_id]["probabilities"] for sample_id in sample_ids]
            for member in members
        ],
        axis=0,
    )
    return sample_ids, labels, probabilities


def log_probability_features(
    groups: list[np.ndarray],
    sample_ids: list[str] | None = None,
    context_offsets: tuple[int, ...] = (),
) -> np.ndarray:
    features = []
    neighbor_indices: dict[int, np.ndarray] = {}
    if context_offsets:
        if sample_ids is None:
            raise ValueError("sample_ids are required for contextual fusion")
        parsed = [
            (sample_id.rsplit(":", 1)[0], int(sample_id.rsplit(":", 1)[1]))
            for sample_id in sample_ids
        ]
        lookup = {value: index for index, value in enumerate(parsed)}
        for offset in context_offsets:
            neighbor_indices[offset] = np.asarray(
                [lookup.get((conversation, utterance + offset), -1) for conversation, utterance in parsed],
                dtype=np.int64,
            )
    for probabilities in groups:
        values = np.log(np.clip(probabilities, 1e-7, 1.0))
        values = values - values.mean(axis=1, keepdims=True)
        features.append(values)
        for offset in context_offsets:
            indices = neighbor_indices[offset]
            valid = indices >= 0
            neighbors = np.zeros_like(values)
            neighbors[valid] = values[indices[valid]]
            features.extend([neighbors, valid[:, None].astype(values.dtype)])
    return np.concatenate(features, axis=1)


def metrics(labels: np.ndarray, predictions: np.ndarray) -> dict:
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "weighted_f1": float(
            f1_score(labels, predictions, average="weighted", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(labels, predictions, average="macro", zero_division=0)
        ),
        "per_class_f1": f1_score(
            labels,
            predictions,
            average=None,
            labels=np.arange(7),
            zero_division=0,
        ).tolist(),
    }


def optimize_class_bias(
    probabilities: np.ndarray,
    labels: np.ndarray,
    max_abs_bias: float = 0.75,
) -> tuple[np.ndarray, dict]:
    """Fit seven low-capacity decision offsets on out-of-fold probabilities.

    The search changes only the final argmax decision and is optimized against
    validation OOF Weighted-F1.  Centering removes the unidentifiable shared
    offset, while the hard bound limits post-hoc overfitting.
    """

    logits = np.log(np.clip(probabilities, 1e-9, 1.0))
    bias = np.zeros(probabilities.shape[1], dtype=np.float64)

    def score(candidate: np.ndarray) -> float:
        return float(
            f1_score(
                labels,
                (logits + candidate).argmax(axis=1),
                average="weighted",
                zero_division=0,
            )
        )

    best_score = score(bias)
    for step in (0.25, 0.1, 0.04, 0.02):
        improved = True
        while improved:
            improved = False
            for class_index in range(probabilities.shape[1]):
                local_best = bias.copy()
                local_score = best_score
                for direction in (-1.0, 1.0):
                    candidate = bias.copy()
                    candidate[class_index] = np.clip(
                        candidate[class_index] + direction * step,
                        -max_abs_bias,
                        max_abs_bias,
                    )
                    candidate -= candidate.mean()
                    candidate = np.clip(candidate, -max_abs_bias, max_abs_bias)
                    candidate_score = score(candidate)
                    if candidate_score > local_score + 1e-12:
                        local_best, local_score = candidate, candidate_score
                if local_score > best_score + 1e-12:
                    bias, best_score = local_best, local_score
                    improved = True
    predictions = (logits + bias).argmax(axis=1)
    return bias, metrics(labels, predictions)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validation-selected supervised fusion without test-label tuning."
    )
    parser.add_argument("--spec", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--selection-only",
        action="store_true",
        help="Run grouped validation CV without reading or scoring test predictions.",
    )
    parser.add_argument(
        "--optimize-decision-bias",
        action="store_true",
        help=(
            "Learn bounded per-class argmax offsets from validation OOF "
            "probabilities to align selection with Weighted-F1."
        ),
    )
    args = parser.parse_args()

    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    validation_groups, test_groups = [], []
    validation_ids = test_ids = validation_labels = test_labels = None
    for name, members in spec["groups"].items():
        val_paths = [member["validation"] for member in members]
        test_paths = [member["test"] for member in members]
        current_val_ids, current_val_labels, val_probabilities = group_probabilities(val_paths)
        if not args.selection_only:
            current_test_ids, current_test_labels, test_probabilities = group_probabilities(
                test_paths
            )
        if validation_ids is not None and current_val_ids != validation_ids:
            raise ValueError(f"Validation sample order differs for group {name}")
        if (
            not args.selection_only
            and test_ids is not None
            and current_test_ids != test_ids
        ):
            raise ValueError(f"Test sample order differs for group {name}")
        validation_ids, validation_labels = current_val_ids, current_val_labels
        if not args.selection_only:
            test_ids, test_labels = current_test_ids, current_test_labels
        validation_groups.append(val_probabilities)
        if not args.selection_only:
            test_groups.append(test_probabilities)

    context_offsets = tuple(int(value) for value in spec.get("context_offsets", []))
    validation_features = log_probability_features(
        validation_groups, validation_ids, context_offsets
    )
    test_features = (
        None
        if args.selection_only
        else log_probability_features(test_groups, test_ids, context_offsets)
    )
    conversation_groups = np.asarray(
        [sample_id.rsplit(":", 1)[0] for sample_id in validation_ids]
    )
    splitter = StratifiedGroupKFold(
        n_splits=args.folds, shuffle=True, random_state=args.seed
    )
    candidates = spec.get("regularization", [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0])
    cross_validation = []
    for regularization in candidates:
        classifier = LogisticRegression(C=float(regularization), max_iter=3000)
        oof_probabilities = cross_val_predict(
            classifier,
            validation_features,
            validation_labels,
            groups=conversation_groups,
            cv=splitter,
            method="predict_proba",
        )
        predictions = oof_probabilities.argmax(axis=1)
        result = {
            "C": float(regularization),
            **metrics(validation_labels, predictions),
        }
        if args.optimize_decision_bias:
            decision_bias, calibrated = optimize_class_bias(
                oof_probabilities, validation_labels
            )
            result = {
                "C": float(regularization),
                **calibrated,
                "uncalibrated_metrics": metrics(validation_labels, predictions),
                "decision_bias": decision_bias.tolist(),
            }
        cross_validation.append(result)
    selected = max(cross_validation, key=lambda result: result["weighted_f1"])
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.selection_only:
        report = {
            "selection_protocol": (
                "StratifiedGroupKFold by validation conversation; test predictions "
                "were not read"
            ),
            "groups": list(spec["groups"]),
            "context_offsets": list(context_offsets),
            "decision_bias_search": bool(args.optimize_decision_bias),
            "cross_validation": cross_validation,
            "selected_C": selected["C"],
            "selected_cv_metrics": selected,
        }
        (output_dir / "selection_metrics.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        print(json.dumps(report, indent=2))
        return
    classifier = LogisticRegression(C=selected["C"], max_iter=3000)
    classifier.fit(validation_features, validation_labels)
    test_probabilities = classifier.predict_proba(test_features)
    decision_bias = np.asarray(
        selected.get("decision_bias", np.zeros(test_probabilities.shape[1])),
        dtype=np.float64,
    )
    calibrated_logits = np.log(np.clip(test_probabilities, 1e-9, 1.0)) + decision_bias
    calibrated_logits -= calibrated_logits.max(axis=1, keepdims=True)
    test_probabilities = np.exp(calibrated_logits)
    test_probabilities /= test_probabilities.sum(axis=1, keepdims=True)
    test_predictions = test_probabilities.argmax(axis=1)

    with (output_dir / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for sample_id, label, prediction, probabilities in zip(
            test_ids, test_labels, test_predictions, test_probabilities
        ):
            handle.write(
                json.dumps(
                    {
                        "sample_id": sample_id,
                        "target": int(label),
                        "prediction": int(prediction),
                        "probabilities": probabilities.tolist(),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    report = {
        "selection_protocol": "StratifiedGroupKFold by validation conversation; test labels excluded",
        "groups": list(spec["groups"]),
        "context_offsets": list(context_offsets),
        "decision_bias_search": bool(args.optimize_decision_bias),
        "decision_bias": decision_bias.tolist(),
        "cross_validation": cross_validation,
        "selected_C": selected["C"],
        "selected_cv_metrics": selected,
        "test_metrics": metrics(test_labels, test_predictions),
        "classifier_intercept": classifier.intercept_.tolist(),
        "classifier_coefficients": classifier.coef_.tolist(),
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
