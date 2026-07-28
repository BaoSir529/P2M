from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from p2m.data.persona import TRAIT_ORDER
from p2m.data.persona_questionnaire import MINI_IPIP_ITEMS
from p2m.tools.prepare_unseen_questionnaire import HUMAN_SPEAKERS, NON_PERSON_SPEAKER
from p2m.tools.score_persona_questionnaire import icc_2k, sha256


ITEM_BY_ID = {item.item_id: item for item in MINI_IPIP_ITEMS}
RATER_FILENAME = re.compile(r"rater_\d+$")
REQUIRED_COLUMNS = {
    "rater_id",
    "dataset",
    "speaker",
    "item_id",
    "observer_statement",
    "response_1_to_5",
}


def read_unseen_form(
    path: Path, *, rater_id_source: str = "filename"
) -> tuple[str, str, dict[tuple[str, int], int]]:
    """Validate one frozen seven-speaker observer questionnaire.

    The returned identities are ``(effective_id, declared_id, responses)``.
    ``filename`` identity mode is intentional: the returned forms contain a
    known copy/paste error in which every internal ID is ``rater_01``.  Keeping
    the raw files unchanged and recording both identities makes that correction
    auditable.
    """

    path = Path(path).expanduser().resolve()
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not REQUIRED_COLUMNS.issubset(reader.fieldnames):
            missing = sorted(REQUIRED_COLUMNS - set(reader.fieldnames or ()))
            raise ValueError(f"Form {path} is missing required columns {missing}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"Empty unseen-speaker questionnaire form: {path}")

    declared_ids = {row["rater_id"].strip() for row in rows}
    if len(declared_ids) != 1 or "" in declared_ids:
        raise ValueError(f"Form {path} must contain one non-empty declared rater_id")
    declared_id = next(iter(declared_ids))
    if rater_id_source == "filename":
        if not RATER_FILENAME.fullmatch(path.stem):
            raise ValueError(
                f"Filename-derived identity requires a name like rater_01.csv: {path}"
            )
        effective_id = path.stem
    elif rater_id_source == "form":
        effective_id = declared_id
    else:
        raise ValueError("rater_id_source must be 'filename' or 'form'")

    responses: dict[tuple[str, int], int] = {}
    for row in rows:
        dataset = row["dataset"].strip().lower()
        speaker = " ".join(row["speaker"].strip().lower().split())
        if dataset != "meld":
            raise ValueError(f"Unseen questionnaire row must use dataset='meld': {row}")
        try:
            item_id = int(row["item_id"])
        except ValueError as error:
            raise ValueError(f"Invalid item_id in {path}: {row['item_id']!r}") from error
        item = ITEM_BY_ID.get(item_id)
        if item is None:
            raise ValueError(f"Unknown Mini-IPIP item {item_id} in {path}")
        if row["observer_statement"].strip() != item.text:
            raise ValueError(
                f"Frozen statement changed for item {item_id} in {path}"
            )
        key = (speaker, item_id)
        if key in responses:
            raise ValueError(f"Duplicate unseen questionnaire row {key} in {path}")
        raw = row["response_1_to_5"].strip()
        if not raw:
            raise ValueError(f"Missing response for {key} in {path}")
        try:
            response = int(raw)
        except ValueError as error:
            raise ValueError(f"Response for {key} must be an integer from 1 to 5") from error
        if response not in range(1, 6):
            raise ValueError(f"Response for {key} must be an integer from 1 to 5")
        responses[key] = response

    expected = {
        (speaker, item.item_id)
        for speaker in HUMAN_SPEAKERS
        for item in MINI_IPIP_ITEMS
    }
    if set(responses) != expected:
        missing = sorted(expected - set(responses))
        extra = sorted(set(responses) - expected)
        raise ValueError(
            f"Form {path} does not match the frozen seven-person roster; "
            f"missing={missing[:3]}, extra={extra[:3]}"
        )
    return effective_id, declared_id, responses


def aggregate_unseen_forms(
    paths: list[Path], *, rater_id_source: str = "filename"
) -> dict:
    if len(paths) != 3:
        raise ValueError("Exactly three unseen-speaker questionnaire forms are required")
    resolved = [Path(path).expanduser().resolve() for path in paths]
    forms = [
        read_unseen_form(path, rater_id_source=rater_id_source) for path in resolved
    ]
    effective_ids = [form[0] for form in forms]
    if len(set(effective_ids)) != 3:
        raise ValueError("The three forms must resolve to distinct effective rater IDs")

    trait_scores: dict[tuple[str, str, str], float] = {}
    for effective_id, _, responses in forms:
        grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
        for (speaker, item_id), response in responses.items():
            item = ITEM_BY_ID[item_id]
            grouped[(speaker, item.trait)].append(
                float(6 - response if item.reverse else response)
            )
        for (speaker, trait), values in grouped.items():
            if len(values) != 4:
                raise RuntimeError(
                    f"Expected four Mini-IPIP items for {speaker}/{trait}, got {len(values)}"
                )
            trait_scores[(effective_id, speaker, trait)] = float(np.mean(values))

    speaker_records = {}
    for speaker in HUMAN_SPEAKERS:
        traits = {}
        per_rater = {}
        for trait in TRAIT_ORDER:
            values = [trait_scores[(rater, speaker, trait)] for rater in effective_ids]
            traits[trait] = (float(np.mean(values)) - 1.0) / 4.0
            per_rater[trait] = dict(zip(effective_ids, values))
        speaker_records[speaker] = {
            "traits": traits,
            "per_rater_mean_1_to_5": per_rater,
        }

    icc_by_trait = {}
    for trait in TRAIT_ORDER:
        matrix = np.asarray(
            [
                [trait_scores[(rater, speaker, trait)] for rater in effective_ids]
                for speaker in HUMAN_SPEAKERS
            ],
            dtype=np.float64,
        )
        icc_by_trait[trait] = icc_2k(matrix)

    response_by_rater = {form[0]: form[2] for form in forms}
    pairwise = {}
    for left, right in combinations(effective_ids, 2):
        keys = sorted(response_by_rater[left])
        left_values = np.asarray([response_by_rater[left][key] for key in keys])
        right_values = np.asarray([response_by_rater[right][key] for key in keys])
        pairwise[f"{left}__{right}"] = {
            "exact_agreement": float(np.mean(left_values == right_values)),
            "mean_absolute_difference": float(
                np.mean(np.abs(left_values - right_values))
            ),
        }

    source_files = []
    for path, (effective_id, declared_id, responses) in zip(resolved, forms):
        source_files.append(
            {
                "path": str(path),
                "sha256": sha256(path),
                "effective_rater_id": effective_id,
                "declared_rater_id": declared_id,
                "identity_corrected_from_filename": effective_id != declared_id,
                "response_distribution": {
                    str(key): value
                    for key, value in sorted(Counter(responses.values()).items())
                },
            }
        )

    return {
        "schema_version": 1,
        "experiment": "MELD unseen-speaker observer Persona prior",
        "instrument": "20-item Mini-IPIP converted to third-person observer form",
        "trait_order": list(TRAIT_ORDER),
        "normalization": "reverse-keyed item means mapped linearly from [1,5] to [0,1]",
        "rater_identity_source": rater_id_source,
        "rater_ids": effective_ids,
        "source_files": source_files,
        "diagnostics": {
            "icc_2k": {"meld": icc_by_trait},
            "pairwise_raw_response_agreement": pairwise,
        },
        "datasets": {"meld": {"speakers": speaker_records}},
        "excluded_non_person_speaker": {
            "speaker": NON_PERSON_SPEAKER,
            "reason": "recorded instruction rather than a person; retain Other fallback",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate and aggregate three MELD unseen-speaker observer forms."
    )
    parser.add_argument("forms", nargs=3)
    parser.add_argument(
        "--rater-id-source", choices=("filename", "form"), default="filename"
    )
    parser.add_argument(
        "--output",
        default=(
            "experiments/unseen_speaker/questionnaire/"
            "observer_persona_priors.json"
        ),
    )
    args = parser.parse_args()
    paths = [Path(value) for value in args.forms]
    payload = aggregate_unseen_forms(paths, rater_id_source=args.rater_id_source)
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(output),
                "rater_ids": payload["rater_ids"],
                "diagnostics": payload["diagnostics"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
