from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from p2m.data.datamodule import P2MDataModule
from p2m.data.persona import load_persona_prior_file
from p2m.data.persona_questionnaire import PERSONA_ROSTER
from p2m.lightning import P2MLightningModule
from p2m.tools.evaluate_persona_construction import compatible_state_dict
from p2m.tools.evaluate_persona_holdout import CONDITIONS, predict
from p2m.tools.unseen_speaker_persona import (
    classification_metrics,
    load_run,
    summarize_paired_deltas,
    summarize_seed_metrics,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate one MELD Persona-holdout character on one GPU."
    )
    parser.add_argument("--run-root", default="artifacts/outputs/meld")
    parser.add_argument(
        "--run-prefix", default="plm_roberta_large_persona_unseen_"
    )
    parser.add_argument("--speaker", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[13, 21, 42, 87, 100])
    parser.add_argument(
        "--expected-variant", choices=("full", "advanced"), default="advanced"
    )
    parser.add_argument(
        "--human-persona-file",
        default="experiments/persona_questionnaire/observer_persona_priors.json",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    speaker = args.speaker.strip().lower()
    roster = tuple(PERSONA_ROSTER["meld"])
    if speaker not in roster:
        raise ValueError(f"Unknown MELD main character {speaker!r}; expected {roster}")
    human_priors, human_payload = load_persona_prior_file(
        args.human_persona_file, "meld"
    )
    if speaker not in human_priors:
        raise ValueError(f"Human Persona file is missing {speaker!r}")

    run_root = Path(args.run_root).expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    data_module = None
    module = None
    dataset_config = None
    model_config = None
    metadata_by_id = None
    test_loader = None
    train_distribution = None
    canonical_ids = None
    canonical_labels = None
    emotion_labels = None
    num_classes = None
    probabilities: dict[int, dict[str, np.ndarray]] = {}
    seed_results = []
    run_records = []

    for seed in args.seeds:
        run_dir = run_root / f"{args.run_prefix}{speaker}" / f"seed{seed}"
        config, result, variant, actual_seed = load_run(run_dir)
        config["training"]["batch_size"] = args.batch_size
        if actual_seed != seed or variant != args.expected_variant:
            raise ValueError(f"Unexpected run metadata in {run_dir}")
        masked = config["dataset"].get("persona_mask_speakers", [])
        if masked != [speaker]:
            raise ValueError(
                f"Run {run_dir} must mask only {speaker!r}, got {masked}"
            )

        if data_module is None:
            data_module = P2MDataModule(config, variant)
            data_module.setup("fit")
            dataset_config = config["dataset"]
            model_config = {
                "model": config["model"],
                variant: config.get(variant, {}),
            }
            metadata_by_id = {
                sample["sample_id"]: sample
                for sample in data_module.test_dataset.samples
            }
            speaker_index = data_module.data_info.speaker_names.index(speaker)
            if bool(data_module.data_info.persona_valid_mask[speaker_index]):
                raise RuntimeError(f"Held-out speaker {speaker} still has a valid prior")
            train_distribution = data_module.data_info.persona_distributions[
                speaker_index
            ].clone()
            test_loader = data_module.test_dataloader()
            module = P2MLightningModule(
                data_module.data_info, config, variant, seed, str(run_dir)
            )
            module.to(device).eval()
            num_classes = data_module.data_info.num_emotions
            emotion_labels = list(config["dataset"]["emotion_labels"])
        elif config["dataset"] != dataset_config:
            raise ValueError(f"Dataset configuration differs across seeds for {speaker}")
        elif {
            "model": config["model"],
            variant: config.get(variant, {}),
        } != model_config:
            raise ValueError(f"Model configuration differs across seeds for {speaker}")

        checkpoint_path = Path(result["best_checkpoint"])
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        incompatible = module.load_state_dict(
            compatible_state_dict(checkpoint), strict=False
        )
        allowed = {"model.emotion_log_priors"}
        if set(incompatible.missing_keys) - allowed or incompatible.unexpected_keys:
            raise RuntimeError(
                f"Checkpoint mismatch for {checkpoint_path}: {incompatible}"
            )
        module.eval()

        condition_predictions = {}
        probabilities[seed] = {}
        for condition in CONDITIONS:
            sample_ids, labels, condition_probabilities = predict(
                module,
                test_loader,
                metadata_by_id,
                speaker,
                train_distribution,
                human_priors[speaker],
                condition,
                device,
            )
            if canonical_ids is None:
                canonical_ids = sample_ids
                canonical_labels = labels
            elif sample_ids != canonical_ids or not np.array_equal(
                labels, canonical_labels
            ):
                raise RuntimeError("Test order or labels differ across holdout runs")
            probabilities[seed][condition] = condition_probabilities
            condition_predictions[condition] = condition_probabilities.argmax(axis=1)

        target_mask = np.asarray(
            [metadata_by_id[value]["speaker"] == speaker for value in canonical_ids]
        )
        scopes = {
            "target_utterances": {
                condition: classification_metrics(
                    canonical_labels[target_mask],
                    prediction[target_mask],
                    num_classes,
                )
                for condition, prediction in condition_predictions.items()
            },
            "full_test": {
                condition: classification_metrics(
                    canonical_labels, prediction, num_classes
                )
                for condition, prediction in condition_predictions.items()
            },
        }
        seed_results.append({"seed": seed, "scopes": scopes})
        run_records.append(
            {
                "seed": seed,
                "run_dir": str(run_dir),
                "checkpoint": str(checkpoint_path),
                "train_emotion_distribution": train_distribution.tolist(),
            }
        )

    target_mask = np.asarray(
        [metadata_by_id[value]["speaker"] == speaker for value in canonical_ids]
    )
    seed_summary = {"target_utterances": {}, "full_test": {}}
    for scope in seed_summary:
        for condition in CONDITIONS:
            seed_summary[scope][condition] = summarize_seed_metrics(
                seed_results, scope, condition
            )
    paired = {
        condition: summarize_paired_deltas(
            seed_results, "target_utterances", condition
        )
        for condition in CONDITIONS[1:]
    }
    ensemble = {
        condition: classification_metrics(
            canonical_labels[target_mask],
            np.stack(
                [probabilities[seed][condition] for seed in args.seeds]
            ).mean(axis=0).argmax(axis=1)[target_mask],
            num_classes,
        )
        for condition in CONDITIONS
    }

    json_payload = {
        "schema_version": 1,
        "speaker": speaker,
        "seeds": args.seeds,
        "model_variant": args.expected_variant,
        "emotion_labels": emotion_labels,
        "inference_batch_size": args.batch_size,
        "human_persona_file": str(Path(args.human_persona_file).resolve()),
        "human_questionnaire_diagnostics": human_payload.get("diagnostics", {}),
        "num_target_utterances": int(target_mask.sum()),
        "runs": run_records,
        "seed_results": seed_results,
        "seed_summary": seed_summary,
        "paired_deltas_vs_other": paired,
        "ensemble_target": ensemble,
    }
    json_path = output_dir / f"{speaker}.json"
    npz_path = output_dir / f"{speaker}.npz"
    json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")

    arrays: dict[str, np.ndarray] = {
        "sample_ids": np.asarray(canonical_ids),
        "sample_speakers": np.asarray(
            [metadata_by_id[value]["speaker"] for value in canonical_ids]
        ),
        "labels": canonical_labels,
    }
    for seed in args.seeds:
        for condition in CONDITIONS:
            arrays[f"seed{seed}_{condition}"] = probabilities[seed][condition]
    np.savez_compressed(npz_path, **arrays)
    print(
        json.dumps(
            {
                "speaker": speaker,
                "json": str(json_path),
                "probabilities": str(npz_path),
                "num_target_utterances": int(target_mask.sum()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
