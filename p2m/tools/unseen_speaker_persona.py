from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from p2m.data.datamodule import P2MDataModule
from p2m.data.persona import TRAIT_ORDER, load_persona_prior_file
from p2m.lightning import P2MLightningModule
from p2m.tools.prepare_unseen_questionnaire import HUMAN_SPEAKERS, NON_PERSON_SPEAKER


BASE_CONDITIONS = ("other", "oracle_history")
OBSERVER_CONDITION = "observer_b5"


def classification_metrics(
    labels: np.ndarray, predictions: np.ndarray, num_classes: int
) -> dict:
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    for target, predicted in zip(labels, predictions):
        confusion[int(target), int(predicted)] += 1
    support = confusion.sum(axis=1)
    true_positive = np.diag(confusion).astype(np.float64)
    predicted_count = confusion.sum(axis=0)
    precision = np.divide(
        true_positive,
        predicted_count,
        out=np.zeros_like(true_positive),
        where=predicted_count != 0,
    )
    recall = np.divide(
        true_positive,
        support,
        out=np.zeros_like(true_positive),
        where=support != 0,
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(true_positive),
        where=(precision + recall) != 0,
    )
    total = int(support.sum())
    weights = support / max(total, 1)
    return {
        "num_samples": total,
        "accuracy": float(true_positive.sum() / max(total, 1)),
        "weighted_precision": float((precision * weights).sum()),
        "weighted_recall": float((recall * weights).sum()),
        "weighted_f1": float((f1 * weights).sum()),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "per_class": [
            {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index in range(num_classes)
        ],
        "confusion_matrix": confusion.tolist(),
    }


def summarize_seed_metrics(seed_results: list[dict], scope: str, condition: str) -> dict:
    names = (
        "accuracy",
        "weighted_precision",
        "weighted_recall",
        "weighted_f1",
        "macro_precision",
        "macro_recall",
        "macro_f1",
    )
    summary = {}
    for name in names:
        values = np.asarray(
            [result["scopes"][scope][condition][name] for result in seed_results]
        )
        summary[name] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        }
    return summary


def summarize_paired_deltas(
    seed_results: list[dict], scope: str, condition: str, reference: str = "other"
) -> dict:
    names = (
        "accuracy",
        "weighted_precision",
        "weighted_recall",
        "weighted_f1",
        "macro_precision",
        "macro_recall",
        "macro_f1",
    )
    summary = {}
    for name in names:
        values = np.asarray(
            [
                result["scopes"][scope][condition][name]
                - result["scopes"][scope][reference][name]
                for result in seed_results
            ],
            dtype=np.float64,
        )
        summary[name] = {
            "values": values.tolist(),
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        }
    return summary


def load_run(run_dir: Path) -> tuple[dict, dict, str, int]:
    config = json.loads(
        (run_dir / "resolved_run_config.json").read_text(encoding="utf-8")
    )
    result = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    variant = result.get("model_variant") or result["variant"]
    return config, result, variant, int(result["seed"])


def apply_persona_condition(
    batch: dict,
    sample_ids: list[str],
    metadata_by_id: dict[str, dict],
    selected_speakers: set[str],
    oracle_distributions: dict[str, torch.Tensor],
    observer_priors: dict[str, torch.Tensor],
    condition: str,
    num_emotions: int,
) -> None:
    """Attach the requested prior override to a batch in place.

    The Observer mask is deliberately speaker-specific.  In particular,
    ``hypnosis tape`` has no questionnaire prior and therefore remains on the
    unchanged Other/global fallback even though it belongs to the 59-utterance
    evaluation cohort.
    """

    speakers = [metadata_by_id[value]["speaker"] for value in sample_ids]
    if condition == "other":
        return
    if condition == "oracle_history":
        batch["persona_emotion_distribution"] = torch.stack(
            [
                oracle_distributions.get(speaker, torch.zeros(num_emotions))
                for speaker in speakers
            ]
        )
        batch["persona_override_mask"] = torch.tensor(
            [speaker in selected_speakers for speaker in speakers],
            dtype=torch.bool,
        )
        return
    if condition == OBSERVER_CONDITION:
        batch["persona_prior_override"] = torch.stack(
            [observer_priors.get(speaker, torch.zeros(5)) for speaker in speakers]
        )
        batch["persona_override_mask"] = torch.tensor(
            [
                speaker in selected_speakers and speaker in observer_priors
                for speaker in speakers
            ],
            dtype=torch.bool,
        )
        return
    raise ValueError(f"Unknown unseen-speaker Persona condition: {condition}")


def predict(
    module: P2MLightningModule,
    loader,
    metadata_by_id: dict[str, dict],
    selected_speakers: set[str],
    oracle_distributions: dict[str, torch.Tensor],
    observer_priors: dict[str, torch.Tensor],
    condition: str,
    device: torch.device,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    sample_ids_all: list[str] = []
    labels_all = []
    probabilities_all = []
    with torch.inference_mode():
        for batch in loader:
            sample_ids = batch.pop("sample_id")
            apply_persona_condition(
                batch,
                sample_ids,
                metadata_by_id,
                selected_speakers,
                oracle_distributions,
                observer_priors,
                condition,
                module.model.data_info.num_emotions,
            )
            batch = {key: value.to(device) for key, value in batch.items()}
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                logits = module(batch).emotion_logits
            sample_ids_all.extend(sample_ids)
            labels_all.append(batch["emotion_labels"].detach().cpu())
            probabilities_all.append(logits.softmax(dim=-1).float().cpu())
    return (
        sample_ids_all,
        torch.cat(labels_all).numpy(),
        torch.cat(probabilities_all).numpy(),
    )


def render_confusion(matrix: list[list[int]], labels: list[str]) -> str:
    header = "| true \\ pred | " + " | ".join(labels) + " |"
    separator = "|---|" + "---:|" * len(labels)
    rows = [
        "| " + label + " | " + " | ".join(str(value) for value in row) + " |"
        for label, row in zip(labels, matrix)
    ]
    return "\n".join([header, separator, *rows])


def render_markdown(payload: dict) -> str:
    labels = payload["emotion_labels"]
    selected = payload["selection"]["selected_speakers"]
    conditions = payload["conditions"]
    lines = [
        "# MELD unseen-speaker Persona analysis",
        "",
        "## Result status and interpretation boundary",
        "",
        "This is a controlled in-depth diagnostic, not a leakage-free deployment result. The `oracle_history` condition constructs each selected unseen speaker's emotion-frequency vector from that speaker's held-out test labels. It therefore tests whether the already trained Persona encoder can interpret an unseen speaker prior expressed in the same five-dimensional system; it must not be reported as ordinary blind test performance.",
        "",
        "The default `other` condition is the implementation's shared global-mean Persona fallback for an unknown speaker. It is equivalent to an Other bucket in function, although it is not a separately parameterized speaker classifier class.",
        "",
    ]
    if OBSERVER_CONDITION in conditions:
        lines.extend(
            [
                "The `observer_b5` condition uses three-rater Mini-IPIP priors frozen before evaluation and does not use test emotion labels. It is observer-rated/transductive because the raters viewed held-out conversation content. Seven human characters receive questionnaire priors; `hypnosis tape` remains on the identical Other fallback because it is a recording rather than a person.",
                "",
            ]
        )
    lines.extend(
        [
            "## Cohort selection",
            "",
            f"- Natural test-unseen speakers: {payload['selection']['num_unseen_speakers']} speakers / {payload['selection']['num_unseen_utterances']} utterances.",
            f"- Speakers with at least 10 test utterances: {payload['selection']['num_at_threshold_10']} (the originally suggested threshold is empty).",
            f"- Operational threshold: at least {payload['selection']['minimum_test_utterances']} test utterances.",
            f"- Selected cohort: {len(selected)} speakers / {payload['selection']['num_selected_utterances']} target utterances / {payload['selection']['num_selected_conversations']} conversations.",
            "",
            "| speaker | test utterances | oracle emotion distribution |",
            "|---|---:|---|",
        ]
    )
    for speaker in selected:
        distribution = payload["selection"]["oracle_distributions"][speaker]
        lines.append(
            f"| {speaker} | {payload['selection']['test_counts'][speaker]} | "
            + ", ".join(f"{label}={value:.3f}" for label, value in zip(labels, distribution))
            + " |"
        )
    lines.extend(["", "## Five-seed results", ""])
    for scope, title in (
        ("unseen_utterances", "Selected unseen-speaker utterances (primary)"),
        ("selected_conversations", "All utterances in conversations containing the cohort"),
    ):
        lines.extend(
            [
                f"### {title}",
                "",
                "| condition | Acc. | W-P | W-R | W-F1 | M-F1 |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for condition in conditions:
            values = payload["seed_summary"][scope][condition]
            formatted = []
            for name in (
                "accuracy",
                "weighted_precision",
                "weighted_recall",
                "weighted_f1",
                "macro_f1",
            ):
                formatted.append(
                    f"{100 * values[name]['mean']:.2f}±{100 * values[name]['std']:.2f}"
                )
            lines.append(f"| {condition} | " + " | ".join(formatted) + " |")
        lines.extend(["", "Five-seed probability-ensemble confusion matrices:", ""])
        for condition in conditions:
            ensemble = payload["ensemble"][scope][condition]
            lines.extend(
                [
                    f"#### {condition}",
                    "",
                    render_confusion(ensemble["confusion_matrix"], labels),
                    "",
                ]
            )
    lines.extend(
        [
            "## Reproduction",
            "",
            "The JSON beside this report records every run directory, checkpoint, seed, cohort member, label distribution, per-seed metric, ensemble metric, and confusion matrix. Re-run with the command recorded in `command`.",
            "",
            "## Paired changes relative to Other",
            "",
            "The JSON records all five per-seed deltas and their mean/standard deviation for every metric and scope. Positive values indicate improvement over the unchanged Other fallback.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare Other, oracle history, and observer B5 Persona on MELD unseen speakers."
    )
    parser.add_argument("--run-dirs", nargs="+", required=True)
    parser.add_argument(
        "--observer-persona-file",
        help=(
            "Optional JSON from score_unseen_questionnaire. When supplied, "
            "adds the observer_b5 condition."
        ),
    )
    parser.add_argument("--minimum-test-utterances", type=int, default=5)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--output",
        default="experiments/unseen_speaker/unseen_speaker_persona_results.json",
    )
    args = parser.parse_args()
    if args.minimum_test_utterances < 1:
        raise ValueError("--minimum-test-utterances must be positive")

    run_dirs = [Path(value).expanduser().resolve() for value in args.run_dirs]
    loaded = [load_run(path) for path in run_dirs]
    first_config, _, first_variant, _ = loaded[0]
    if first_config["dataset"]["name"] != "meld":
        raise ValueError("This diagnostic is intentionally MELD-only")
    if any(variant != first_variant for _, _, variant, _ in loaded):
        raise ValueError("All checkpoints must use the same model variant")

    observer_priors: dict[str, torch.Tensor] = {}
    observer_payload = None
    observer_path = None
    if args.observer_persona_file:
        observer_path = Path(args.observer_persona_file).expanduser().resolve()
        observer_priors, observer_payload = load_persona_prior_file(
            observer_path, "meld"
        )
        expected_observers = set(HUMAN_SPEAKERS)
        if set(observer_priors) != expected_observers:
            missing = sorted(expected_observers - set(observer_priors))
            extra = sorted(set(observer_priors) - expected_observers)
            raise ValueError(
                "Observer Persona file must contain exactly the frozen seven human "
                f"unseen speakers; missing={missing}, extra={extra}"
            )
        if NON_PERSON_SPEAKER in observer_priors:
            raise ValueError(
                f"{NON_PERSON_SPEAKER!r} must not receive an observer B5 prior"
            )
    conditions = BASE_CONDITIONS + (
        (OBSERVER_CONDITION,) if observer_priors else ()
    )

    data_module = P2MDataModule(first_config, first_variant)
    data_module.setup("fit")
    train_speakers = {sample["speaker"] for sample in data_module.train_dataset.samples}
    test_samples = data_module.test_dataset.samples
    metadata_by_id = {sample["sample_id"]: sample for sample in test_samples}
    unseen_counts = Counter(
        sample["speaker"]
        for sample in test_samples
        if sample["speaker"] not in train_speakers
    )
    selected_speakers = {
        speaker
        for speaker, count in unseen_counts.items()
        if count >= args.minimum_test_utterances
    }
    if not selected_speakers:
        raise ValueError(
            "No MELD test-unseen speaker satisfies the requested frequency threshold"
        )
    if observer_priors:
        expected_cohort = set(HUMAN_SPEAKERS) | {NON_PERSON_SPEAKER}
        if selected_speakers != expected_cohort:
            raise ValueError(
                "Observer B5 evaluation is frozen to the eight-speaker/59-utterance "
                f"cohort; selected={sorted(selected_speakers)}"
            )
    selected_samples = [
        sample for sample in test_samples if sample["speaker"] in selected_speakers
    ]
    selected_conversations = {sample["conversation_id"] for sample in selected_samples}
    num_classes = data_module.data_info.num_emotions
    oracle_counts = {
        speaker: torch.bincount(
            torch.tensor(
                [
                    sample["emotion_id"]
                    for sample in selected_samples
                    if sample["speaker"] == speaker
                ]
            ),
            minlength=num_classes,
        ).float()
        for speaker in selected_speakers
    }
    oracle_distributions = {
        speaker: values / values.sum() for speaker, values in oracle_counts.items()
    }
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    seed_results = []
    probabilities_by_condition: dict[str, list[np.ndarray]] = defaultdict(list)
    canonical_ids = None
    canonical_labels = None
    for run_dir, (config, result, variant, seed) in zip(run_dirs, loaded):
        if config["dataset"] != first_config["dataset"]:
            raise ValueError("All run directories must use the same MELD dataset configuration")
        module = P2MLightningModule(
            data_module.data_info, config, variant, seed, str(run_dir)
        )
        checkpoint_path = Path(result["best_checkpoint"])
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state_dict = dict(checkpoint["state_dict"])
        # The initial Full checkpoints predate the ClassifierHead wrapper.  Its
        # shallow linear parameters are numerically identical after this rename.
        for head in ("emotion_head", "sentiment_head", "speaker_head"):
            for parameter in ("weight", "bias"):
                legacy = f"model.{head}.{parameter}"
                current = f"model.{head}.network.{parameter}"
                if legacy in state_dict and current not in state_dict:
                    state_dict[current] = state_dict.pop(legacy)
        incompatible = module.load_state_dict(state_dict, strict=False)
        allowed = {"model.emotion_log_priors"}
        missing = set(incompatible.missing_keys) - allowed
        unexpected = set(incompatible.unexpected_keys) - allowed
        if missing or unexpected:
            raise RuntimeError(
                f"Checkpoint mismatch for {checkpoint_path}; missing={sorted(missing)}, unexpected={sorted(unexpected)}"
            )
        module.to(device).eval()
        condition_outputs = {}
        condition_probabilities = {}
        for condition in conditions:
            sample_ids, labels, probabilities = predict(
                module,
                data_module.test_dataloader(),
                metadata_by_id,
                selected_speakers,
                oracle_distributions,
                observer_priors,
                condition,
                device,
            )
            if canonical_ids is None:
                canonical_ids, canonical_labels = sample_ids, labels
            elif sample_ids != canonical_ids or not np.array_equal(labels, canonical_labels):
                raise RuntimeError("Prediction order differs across runs or conditions")
            probabilities_by_condition[condition].append(probabilities)
            condition_outputs[condition] = probabilities.argmax(axis=1)
            condition_probabilities[condition] = probabilities
        scope_masks = {
            "unseen_utterances": np.asarray(
                [metadata_by_id[value]["speaker"] in selected_speakers for value in canonical_ids]
            ),
            "selected_conversations": np.asarray(
                [
                    metadata_by_id[value]["conversation_id"] in selected_conversations
                    for value in canonical_ids
                ]
            ),
        }
        scopes = {}
        for scope, mask in scope_masks.items():
            scopes[scope] = {
                condition: classification_metrics(
                    canonical_labels[mask], predictions[mask], num_classes
                )
                for condition, predictions in condition_outputs.items()
            }
        selected_conversation_predictions = {}
        conversation_mask = scope_masks["selected_conversations"]
        selected_indices = np.flatnonzero(conversation_mask)
        for condition in conditions:
            selected_conversation_predictions[condition] = [
                {
                    "sample_id": canonical_ids[index],
                    "conversation_id": metadata_by_id[canonical_ids[index]][
                        "conversation_id"
                    ],
                    "speaker": metadata_by_id[canonical_ids[index]]["speaker"],
                    "is_selected_unseen_speaker": metadata_by_id[
                        canonical_ids[index]
                    ]["speaker"]
                    in selected_speakers,
                    "target": int(canonical_labels[index]),
                    "prediction": int(condition_outputs[condition][index]),
                    "probabilities": condition_probabilities[condition][index].tolist(),
                }
                for index in selected_indices
            ]
        seed_results.append(
            {
                "seed": seed,
                "run_dir": str(run_dir),
                "checkpoint": str(checkpoint_path),
                "scopes": scopes,
                "selected_conversation_predictions": selected_conversation_predictions,
            }
        )

    scope_masks = {
        "unseen_utterances": np.asarray(
            [metadata_by_id[value]["speaker"] in selected_speakers for value in canonical_ids]
        ),
        "selected_conversations": np.asarray(
            [
                metadata_by_id[value]["conversation_id"] in selected_conversations
                for value in canonical_ids
            ]
        ),
    }
    ensemble = {}
    seed_summary = {}
    paired_deltas = {}
    for scope, mask in scope_masks.items():
        ensemble[scope] = {}
        seed_summary[scope] = {}
        paired_deltas[scope] = {}
        for condition in conditions:
            mean_probabilities = np.stack(probabilities_by_condition[condition]).mean(axis=0)
            ensemble[scope][condition] = classification_metrics(
                canonical_labels[mask],
                mean_probabilities.argmax(axis=1)[mask],
                num_classes,
            )
            seed_summary[scope][condition] = summarize_seed_metrics(
                seed_results, scope, condition
            )
            if condition != "other":
                paired_deltas[scope][condition] = summarize_paired_deltas(
                    seed_results, scope, condition
                )

    labels = list(first_config["dataset"]["emotion_labels"])
    sorted_selected = sorted(
        selected_speakers, key=lambda speaker: (-unseen_counts[speaker], speaker)
    )
    command = "python -m p2m.tools.unseen_speaker_persona " + " ".join(
        ["--run-dirs", *map(str, run_dirs)]
    )
    if observer_path is not None:
        command += f" --observer-persona-file {observer_path}"
    command += (
        f" --minimum-test-utterances {args.minimum_test_utterances}"
        f" --device {args.device} --output {Path(args.output).resolve()}"
    )
    payload = {
        "schema_version": 2,
        "experiment": "MELD natural unseen-speaker Persona diagnostic",
        "conditions": list(conditions),
        "interpretation": {
            "other": "unknown-speaker global-mean Persona fallback",
            "oracle_history": (
                "uses held-out test emotion labels and is a diagnostic upper-bound only"
            ),
            **(
                {
                    OBSERVER_CONDITION: (
                        "three-rater Mini-IPIP prior; no test emotion labels, but "
                        "observer-rated/transductive because test conversations were viewed"
                    )
                }
                if observer_priors
                else {}
            ),
        },
        "command": command,
        "model_variant": first_variant,
        "emotion_labels": labels,
        "selection": {
            "num_unseen_speakers": len(unseen_counts),
            "num_unseen_utterances": int(sum(unseen_counts.values())),
            "num_at_threshold_10": int(sum(count >= 10 for count in unseen_counts.values())),
            "minimum_test_utterances": args.minimum_test_utterances,
            "selected_speakers": sorted_selected,
            "test_counts": {speaker: unseen_counts[speaker] for speaker in sorted_selected},
            "num_selected_utterances": len(selected_samples),
            "num_selected_conversations": len(selected_conversations),
            "selected_conversations": sorted(selected_conversations),
            "oracle_distributions": {
                speaker: oracle_distributions[speaker].tolist()
                for speaker in sorted_selected
            },
        },
        "observer_persona": (
            {
                "persona_prior_file": str(observer_path),
                "trait_order": list(TRAIT_ORDER),
                "rated_human_speakers": list(HUMAN_SPEAKERS),
                "fallback_non_person_speaker": NON_PERSON_SPEAKER,
                "questionnaire_diagnostics": observer_payload.get(
                    "diagnostics", {}
                ),
                "priors": {
                    speaker: observer_priors[speaker].tolist()
                    for speaker in HUMAN_SPEAKERS
                },
            }
            if observer_priors
            else None
        ),
        "seed_results": seed_results,
        "seed_summary": seed_summary,
        "paired_deltas_vs_other": paired_deltas,
        "ensemble": ensemble,
    }
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    markdown = output.with_suffix(".md")
    markdown.write_text(render_markdown(payload), encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(output),
                "markdown": str(markdown),
                "selection": payload["selection"],
                "seed_summary": seed_summary,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
