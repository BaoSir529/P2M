from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from p2m.data.datamodule import P2MDataModule
from p2m.data.persona import TRAIT_ORDER, load_persona_prior_file
from p2m.config import load_config
from p2m.lightning import P2MLightningModule
from p2m.tools.unseen_speaker_persona import (
    classification_metrics,
    load_run,
    render_confusion,
    summarize_paired_deltas,
    summarize_seed_metrics,
)


def compatible_state_dict(checkpoint: dict) -> dict:
    state_dict = dict(checkpoint["state_dict"])
    for head in ("emotion_head", "sentiment_head", "speaker_head"):
        for parameter in ("weight", "bias"):
            legacy = f"model.{head}.{parameter}"
            current = f"model.{head}.network.{parameter}"
            if legacy in state_dict and current not in state_dict:
                state_dict[current] = state_dict.pop(legacy)
    return state_dict


def load_run_with_fallback(run_dir: Path, fallback_config: dict | None):
    resolved = run_dir / "resolved_run_config.json"
    if resolved.is_file():
        return load_run(run_dir)
    if fallback_config is None:
        raise FileNotFoundError(
            f"{resolved} is missing; pass --config to reconstruct the legacy run config"
        )
    result = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    checkpoint_path = Path(result["best_checkpoint"])
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    hparams = checkpoint.get("hyper_parameters", {})
    config = copy.deepcopy(fallback_config)
    dataset = result.get("dataset") or hparams.get("dataset")
    variant = result.get("model_variant") or result.get("variant") or hparams.get("variant")
    seed = int(result.get("seed", hparams.get("seed")))
    if config["dataset"]["name"] != dataset:
        raise ValueError(
            f"Fallback config dataset {config['dataset']['name']!r} does not match {dataset!r}"
        )
    if hparams.get("model"):
        config["model"] = hparams["model"]
    if hparams.get("training"):
        config["training"].update(hparams["training"])
    if hparams.get("feature_dims"):
        config["dataset"]["feature_dims"] = list(hparams["feature_dims"])
    return config, result, variant, seed


def predict(
    module: P2MLightningModule,
    loader,
    metadata_by_id: dict[str, dict],
    observer_priors: dict[str, torch.Tensor],
    condition: str,
    device: torch.device,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    sample_ids_all = []
    labels_all = []
    probabilities_all = []
    with torch.inference_mode():
        for batch in loader:
            sample_ids = batch.pop("sample_id")
            if condition == "questionnaire":
                speakers = [metadata_by_id[value]["speaker"] for value in sample_ids]
                batch["persona_prior_override"] = torch.stack(
                    [
                        observer_priors.get(speaker, torch.zeros(5))
                        for speaker in speakers
                    ]
                )
                batch["persona_override_mask"] = torch.tensor(
                    [speaker in observer_priors for speaker in speakers],
                    dtype=torch.bool,
                )
            batch = {key: value.to(device) for key, value in batch.items()}
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                logits = module(batch).emotion_logits
            sample_ids_all.extend(sample_ids)
            labels_all.append(batch["emotion_labels"].cpu())
            probabilities_all.append(logits.softmax(dim=-1).float().cpu())
    return (
        sample_ids_all,
        torch.cat(labels_all).numpy(),
        torch.cat(probabilities_all).numpy(),
    )


def render_markdown(payload: dict) -> str:
    lines = [
        f"# Persona construction comparison: {payload['dataset'].upper()}",
        "",
        "## Experimental control",
        "",
        "The same trained P2M checkpoints, multimodal inputs, test split, and decoding are used in both conditions. `history` uses the checkpoint's original training-history prior. `questionnaire` changes only the five-dimensional prior for speakers covered by the three-rater observer file. This inference-time swap isolates whether the learned Persona encoder preserves useful behavior when the construction source changes.",
        "",
        "The observer JSON is accepted only after all three frozen forms pass exact-roster, completeness, response-range, distinct-rater, and trait-order validation. File hashes and ICC(2,k) are stored in that JSON.",
        "",
        f"- Rated speakers present in test: {len(payload['rated_test_speakers'])}",
        f"- Rated test utterances: {payload['num_rated_test_utterances']}",
        f"- Prior-space Pearson correlation on rated train-seen speakers: {payload['prior_similarity']['pearson_flattened']:.4f}",
        "",
        "## Five-seed results",
        "",
    ]
    for scope, title in (
        ("rated_utterances", "Rated speakers only (primary)"),
        ("full_test", "Complete test split"),
    ):
        lines.extend(
            [
                f"### {title}",
                "",
                "| prior source | Acc. | W-P | W-R | W-F1 | M-F1 |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for condition in ("history", "questionnaire"):
            values = payload["seed_summary"][scope][condition]
            names = (
                "accuracy",
                "weighted_precision",
                "weighted_recall",
                "weighted_f1",
                "macro_f1",
            )
            cells = [
                f"{100 * values[name]['mean']:.2f}±{100 * values[name]['std']:.2f}"
                for name in names
            ]
            lines.append(f"| {condition} | " + " | ".join(cells) + " |")
        lines.append("")
    labels = payload["emotion_labels"]
    lines.extend(["## Five-seed ensemble confusion matrices (rated speakers)", ""])
    for condition in ("history", "questionnaire"):
        lines.extend(
            [
                f"### {condition}",
                "",
                render_confusion(
                    payload["ensemble"]["rated_utterances"][condition][
                        "confusion_matrix"
                    ],
                    labels,
                ),
                "",
            ]
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare history and independently rated questionnaire Persona priors."
    )
    parser.add_argument("--run-dirs", nargs="+", required=True)
    parser.add_argument("--persona-prior-file", required=True)
    parser.add_argument(
        "--config",
        help="Dataset YAML used only when a legacy run lacks resolved_run_config.json.",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    run_dirs = [Path(value).expanduser().resolve() for value in args.run_dirs]
    fallback_config = load_config(args.config) if args.config else None
    loaded = [load_run_with_fallback(path, fallback_config) for path in run_dirs]
    first_config, _, first_variant, _ = loaded[0]
    dataset = first_config["dataset"]["name"]
    observer_priors, prior_payload = load_persona_prior_file(
        args.persona_prior_file, dataset
    )
    if any(variant != first_variant for _, _, variant, _ in loaded):
        raise ValueError("All run directories must use the same model variant")
    data_module = P2MDataModule(first_config, first_variant)
    data_module.setup("fit")
    test_samples = data_module.test_dataset.samples
    metadata_by_id = {sample["sample_id"]: sample for sample in test_samples}
    rated_test_speakers = sorted(
        {sample["speaker"] for sample in test_samples} & set(observer_priors)
    )
    if not rated_test_speakers:
        raise ValueError("No observer-rated speaker occurs in the test split")
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    seed_results = []
    probabilities_by_condition = {"history": [], "questionnaire": []}
    history_priors_by_seed = []
    canonical_ids = None
    canonical_labels = None

    for run_dir, (config, result, variant, seed) in zip(run_dirs, loaded):
        module = P2MLightningModule(
            data_module.data_info, config, variant, seed, str(run_dir)
        )
        checkpoint_path = Path(result["best_checkpoint"])
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        incompatible = module.load_state_dict(
            compatible_state_dict(checkpoint), strict=False
        )
        allowed = {"model.emotion_log_priors"}
        if set(incompatible.missing_keys) - allowed or set(incompatible.unexpected_keys) - allowed:
            raise RuntimeError(
                f"Checkpoint mismatch for {checkpoint_path}: {incompatible}"
            )
        module.to(device).eval()
        history_table = module.model.persona_table()[0].detach().cpu()
        history_priors_by_seed.append(
            {
                speaker: history_table[index].numpy()
                for index, speaker in enumerate(data_module.data_info.speaker_names)
                if speaker in observer_priors
            }
        )
        condition_predictions = {}
        for condition in ("history", "questionnaire"):
            sample_ids, labels, probabilities = predict(
                module,
                data_module.test_dataloader(),
                metadata_by_id,
                observer_priors,
                condition,
                device,
            )
            if canonical_ids is None:
                canonical_ids, canonical_labels = sample_ids, labels
            elif sample_ids != canonical_ids or not np.array_equal(labels, canonical_labels):
                raise RuntimeError("Prediction order differs across conditions or seeds")
            probabilities_by_condition[condition].append(probabilities)
            condition_predictions[condition] = probabilities.argmax(axis=1)
        rated_mask = np.asarray(
            [metadata_by_id[value]["speaker"] in observer_priors for value in canonical_ids]
        )
        scopes = {
            "rated_utterances": {
                condition: classification_metrics(
                    canonical_labels[rated_mask], predictions[rated_mask],
                    data_module.data_info.num_emotions,
                )
                for condition, predictions in condition_predictions.items()
            },
            "full_test": {
                condition: classification_metrics(
                    canonical_labels, predictions, data_module.data_info.num_emotions
                )
                for condition, predictions in condition_predictions.items()
            },
        }
        seed_results.append(
            {
                "seed": seed,
                "run_dir": str(run_dir),
                "checkpoint": str(checkpoint_path),
                "scopes": scopes,
            }
        )

    rated_mask = np.asarray(
        [metadata_by_id[value]["speaker"] in observer_priors for value in canonical_ids]
    )
    scope_masks = {
        "rated_utterances": rated_mask,
        "full_test": np.ones(len(canonical_ids), dtype=bool),
    }
    ensemble = {}
    seed_summary = {}
    paired_deltas = {}
    for scope, mask in scope_masks.items():
        ensemble[scope] = {}
        seed_summary[scope] = {}
        for condition in ("history", "questionnaire"):
            probabilities = np.stack(probabilities_by_condition[condition]).mean(axis=0)
            ensemble[scope][condition] = classification_metrics(
                canonical_labels[mask], probabilities.argmax(axis=1)[mask],
                data_module.data_info.num_emotions,
            )
            seed_summary[scope][condition] = summarize_seed_metrics(
                seed_results, scope, condition
            )
        paired_deltas[scope] = summarize_paired_deltas(
            seed_results, scope, "questionnaire", reference="history"
        )

    similarity_speakers = sorted(set.intersection(*[set(x) for x in history_priors_by_seed]))
    history_average = {
        speaker: np.stack([values[speaker] for values in history_priors_by_seed]).mean(axis=0)
        for speaker in similarity_speakers
    }
    history_flat = np.concatenate([history_average[speaker] for speaker in similarity_speakers])
    observer_flat = np.concatenate(
        [observer_priors[speaker].numpy() for speaker in similarity_speakers]
    )
    pearson = float(np.corrcoef(history_flat, observer_flat)[0, 1])
    payload = {
        "schema_version": 1,
        "dataset": dataset,
        "model_variant": first_variant,
        "emotion_labels": list(first_config["dataset"]["emotion_labels"]),
        "trait_order": list(TRAIT_ORDER),
        "persona_prior_file": str(Path(args.persona_prior_file).resolve()),
        "questionnaire_diagnostics": prior_payload.get("diagnostics", {}),
        "rated_test_speakers": rated_test_speakers,
        "num_rated_test_utterances": int(rated_mask.sum()),
        "prior_similarity": {
            "train_seen_speakers": similarity_speakers,
            "pearson_flattened": pearson,
            "history_mean_by_speaker": {
                speaker: history_average[speaker].tolist()
                for speaker in similarity_speakers
            },
            "questionnaire_by_speaker": {
                speaker: observer_priors[speaker].tolist()
                for speaker in similarity_speakers
            },
        },
        "seed_results": seed_results,
        "seed_summary": seed_summary,
        "paired_deltas_questionnaire_vs_history": paired_deltas,
        "ensemble": ensemble,
    }
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    output.with_suffix(".md").write_text(render_markdown(payload), encoding="utf-8")
    print(json.dumps({"output": str(output), "seed_summary": seed_summary}, indent=2))


if __name__ == "__main__":
    main()
