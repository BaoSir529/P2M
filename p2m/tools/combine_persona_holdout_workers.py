from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from p2m.data.persona_questionnaire import PERSONA_ROSTER
from p2m.tools.evaluate_persona_holdout import (
    CONDITIONS,
    composite_probabilities,
    render_markdown,
)
from p2m.tools.unseen_speaker_persona import (
    classification_metrics,
    summarize_paired_deltas,
    summarize_seed_metrics,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Combine six parallel Persona-holdout evaluation workers."
    )
    parser.add_argument("--worker-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    speakers = tuple(PERSONA_ROSTER["meld"])
    worker_dir = args.worker_dir.expanduser().resolve()
    probabilities = defaultdict(lambda: defaultdict(dict))
    per_speaker = {}
    canonical_ids = None
    canonical_speakers = None
    canonical_labels = None
    emotion_labels = None
    seeds = None
    variant = None
    batch_size = None
    human_file = None
    human_diagnostics = None

    for speaker in speakers:
        record = json.loads(
            (worker_dir / f"{speaker}.json").read_text(encoding="utf-8")
        )
        with np.load(worker_dir / f"{speaker}.npz") as arrays:
            sample_ids = arrays["sample_ids"].tolist()
            sample_speakers = arrays["sample_speakers"]
            labels = arrays["labels"]
            if canonical_ids is None:
                canonical_ids = sample_ids
                canonical_speakers = sample_speakers
                canonical_labels = labels
                emotion_labels = record["emotion_labels"]
                seeds = record["seeds"]
                variant = record["model_variant"]
                batch_size = record["inference_batch_size"]
                human_file = record["human_persona_file"]
                human_diagnostics = record["human_questionnaire_diagnostics"]
            elif (
                sample_ids != canonical_ids
                or not np.array_equal(sample_speakers, canonical_speakers)
                or not np.array_equal(labels, canonical_labels)
                or record["emotion_labels"] != emotion_labels
                or record["seeds"] != seeds
                or record["model_variant"] != variant
            ):
                raise RuntimeError(f"Worker data differs for {speaker}")
            for seed in seeds:
                for condition in CONDITIONS:
                    probabilities[speaker][seed][condition] = arrays[
                        f"seed{seed}_{condition}"
                    ].copy()
        per_speaker[speaker] = {
            key: record[key]
            for key in (
                "num_target_utterances",
                "runs",
                "seed_results",
                "seed_summary",
                "paired_deltas_vs_other",
                "ensemble_target",
            )
        }

    num_classes = len(emotion_labels)
    main_mask = np.isin(canonical_speakers, speakers)
    combined_seed_results = []
    composite_by_seed = defaultdict(dict)
    for seed in seeds:
        for condition in CONDITIONS:
            composite_by_seed[seed][condition] = composite_probabilities(
                {
                    speaker: probabilities[speaker][seed][condition]
                    for speaker in speakers
                },
                canonical_speakers,
                speakers,
            )
        combined_seed_results.append(
            {
                "seed": seed,
                "scopes": {
                    "main_characters": {
                        condition: classification_metrics(
                            canonical_labels[main_mask],
                            composite_by_seed[seed][condition]
                            .argmax(axis=1)[main_mask],
                            num_classes,
                        )
                        for condition in CONDITIONS
                    },
                    "full_test": {
                        condition: classification_metrics(
                            canonical_labels,
                            composite_by_seed[seed][condition].argmax(axis=1),
                            num_classes,
                        )
                        for condition in CONDITIONS
                    },
                },
            }
        )

    combined_summary = {}
    combined_paired = {}
    combined_ensemble = {}
    ensemble_probabilities = {}
    for scope, mask in (
        ("main_characters", main_mask),
        ("full_test", np.ones(len(canonical_ids), dtype=bool)),
    ):
        combined_summary[scope] = {
            condition: summarize_seed_metrics(
                combined_seed_results, scope, condition
            )
            for condition in CONDITIONS
        }
        combined_paired[scope] = {
            condition: summarize_paired_deltas(
                combined_seed_results, scope, condition
            )
            for condition in CONDITIONS[1:]
        }
        combined_ensemble[scope] = {}
        for condition in CONDITIONS:
            mean_probabilities = np.stack(
                [composite_by_seed[seed][condition] for seed in seeds]
            ).mean(axis=0)
            ensemble_probabilities[condition] = mean_probabilities
            combined_ensemble[scope][condition] = classification_metrics(
                canonical_labels[mask],
                mean_probabilities.argmax(axis=1)[mask],
                num_classes,
            )

    full_test_predictions = [
        {
            "sample_id": sample_id,
            "speaker": str(canonical_speakers[index]),
            "target": int(canonical_labels[index]),
            "conditions": {
                condition: {
                    "prediction": int(
                        ensemble_probabilities[condition][index].argmax()
                    ),
                    "probabilities": ensemble_probabilities[condition][
                        index
                    ].tolist(),
                }
                for condition in CONDITIONS
            },
        }
        for index, sample_id in enumerate(canonical_ids)
    ]
    payload = {
        "schema_version": 1,
        "experiment": "MELD six-main-character Persona holdout",
        "model_variant": variant,
        "definition": (
            "persona-unseen: held-out character utterances remain in supervised "
            "training, but their Persona valid mask is false and training uses Other"
        ),
        "conditions": list(CONDITIONS),
        "speakers": list(speakers),
        "seeds": seeds,
        "inference_batch_size": batch_size,
        "emotion_labels": emotion_labels,
        "human_persona_file": human_file,
        "human_questionnaire_diagnostics": human_diagnostics,
        "per_speaker": per_speaker,
        "combined": {
            "num_main_character_utterances": int(main_mask.sum()),
            "num_full_test_utterances": len(canonical_ids),
            "non_main_policy": "mean probabilities across the six holdout models",
            "seed_results": combined_seed_results,
            "seed_summary": combined_summary,
            "paired_deltas_vs_other": combined_paired,
            "ensemble": combined_ensemble,
            "ensemble_full_test_predictions": full_test_predictions,
        },
    }
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    output.with_suffix(".md").write_text(render_markdown(payload), encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(output),
                "num_main_character_utterances": int(main_mask.sum()),
                "num_full_test_utterances": len(canonical_ids),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
