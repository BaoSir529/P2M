from __future__ import annotations

import json
from pathlib import Path

import torch


TRAIT_ORDER = (
    "openness",
    "conscientiousness",
    "extraversion",
    "agreeableness",
    "neuroticism",
)


def load_persona_prior_file(
    path: str | Path, dataset_name: str
) -> tuple[dict[str, torch.Tensor], dict]:
    """Load normalized observer-rated B5 priors from the experiment JSON.

    The expected JSON is produced by ``score_persona_questionnaire``.  Trait
    values must already be in [0, 1] and use the fixed P2M trait order.  The
    strict validation here prevents a silent O/C/E/A/N column permutation.
    """
    path = Path(path).expanduser().resolve()
    payload = json.loads(path.read_text(encoding="utf-8"))
    trait_order = tuple(payload.get("trait_order", ()))
    if trait_order != TRAIT_ORDER:
        raise ValueError(
            f"Persona trait order must be {list(TRAIT_ORDER)}, got {list(trait_order)}"
        )
    try:
        dataset_payload = payload["datasets"][dataset_name]
        speakers = dataset_payload["speakers"]
    except (KeyError, TypeError) as error:
        raise ValueError(
            f"Persona prior file {path} has no valid {dataset_name!r} speaker table"
        ) from error

    priors: dict[str, torch.Tensor] = {}
    for speaker, record in speakers.items():
        traits = record.get("traits", record) if isinstance(record, dict) else record
        if isinstance(traits, dict):
            missing = [name for name in TRAIT_ORDER if name not in traits]
            if missing:
                raise ValueError(f"Speaker {speaker!r} is missing traits {missing}")
            values = [traits[name] for name in TRAIT_ORDER]
        else:
            values = traits
        tensor = torch.as_tensor(values, dtype=torch.float32)
        if tensor.shape != (5,):
            raise ValueError(f"Speaker {speaker!r} must have exactly five traits")
        if not torch.isfinite(tensor).all() or ((tensor < 0) | (tensor > 1)).any():
            raise ValueError(f"Speaker {speaker!r} traits must be finite values in [0, 1]")
        priors[str(speaker)] = tensor
    if not priors:
        raise ValueError(f"Persona prior file {path} contains no {dataset_name} speakers")
    return priors, payload


def align_persona_priors(
    speaker_names: list[str], priors: dict[str, torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Align an external speaker table to the training speaker vocabulary."""
    table = torch.zeros(len(speaker_names), 5, dtype=torch.float32)
    valid = torch.zeros(len(speaker_names), dtype=torch.bool)
    for index, speaker in enumerate(speaker_names):
        if speaker in priors:
            table[index] = priors[speaker]
            valid[index] = True
    if not valid.any():
        raise ValueError("No externally rated speaker occurs in the training split")
    return table, valid
