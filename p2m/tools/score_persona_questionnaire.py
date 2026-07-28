from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from p2m.data.persona import TRAIT_ORDER
from p2m.data.persona_questionnaire import MINI_IPIP_ITEMS, PERSONA_ROSTER


ITEM_BY_ID = {item.item_id: item for item in MINI_IPIP_ITEMS}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_form(
    path: Path, rater_id_override: str | None = None
) -> tuple[str, dict[tuple[str, str, int], int]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Empty questionnaire form: {path}")
    rater_ids = {row["rater_id"].strip() for row in rows}
    if len(rater_ids) != 1 or "" in rater_ids:
        raise ValueError(f"Form {path} must contain one non-empty rater_id")
    values = {}
    for row in rows:
        key = (row["dataset"].strip(), row["speaker"].strip(), int(row["item_id"]))
        if key in values:
            raise ValueError(f"Duplicate questionnaire row {key} in {path}")
        raw = row["response_1_to_5"].strip()
        if raw == "":
            raise ValueError(f"Missing response for {key} in {path}")
        response = int(raw)
        if response not in range(1, 6):
            raise ValueError(f"Response for {key} must be an integer from 1 to 5")
        values[key] = response
    expected = {
        (dataset, speaker, item.item_id)
        for dataset, speakers in PERSONA_ROSTER.items()
        for speaker in speakers
        for item in MINI_IPIP_ITEMS
    }
    if set(values) != expected:
        missing = sorted(expected - set(values))
        extra = sorted(set(values) - expected)
        raise ValueError(
            f"Form {path} does not match the frozen roster; missing={missing[:3]}, extra={extra[:3]}"
        )
    return rater_id_override or next(iter(rater_ids)), values


def filename_rater_id(path: Path) -> str:
    match = re.fullmatch(r"(rater_\d+)", path.stem)
    if match is None:
        raise ValueError(
            f"Cannot derive rater_id from {path.name}; expected rater_<number>.csv"
        )
    return match.group(1)


def render_markdown(payload: dict) -> str:
    lines = [
        "# Observer Mini-IPIP Persona priors",
        "",
        "## Frozen input audit",
        "",
        f"- Raters: {', '.join(payload['rater_ids'])}",
        f"- ID policy: {payload['rater_id_policy']}",
        f"- Trait order: {', '.join(payload['trait_order'])}",
        "- Reverse-keyed item means are mapped linearly from [1,5] to [0,1].",
        "",
        "| effective rater | reported rater | SHA256 | source |",
        "|---|---|---|---|",
    ]
    for source in payload["source_files"]:
        lines.append(
            f"| {source['effective_rater_id']} | {source['reported_rater_id']} | "
            f"`{source['sha256']}` | `{source['path']}` |"
        )
    for dataset, dataset_payload in payload["datasets"].items():
        lines.extend(
            [
                "",
                f"## {dataset.upper()} aggregated traits",
                "",
                "| speaker | O | C | E | A | N |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for speaker, record in dataset_payload["speakers"].items():
            values = [record["traits"][trait] for trait in payload["trait_order"]]
            lines.append(
                f"| {speaker} | " + " | ".join(f"{value:.4f}" for value in values) + " |"
            )
        lines.extend(
            [
                "",
                "ICC(2,k): "
                + ", ".join(
                    f"{trait}={value:.4f}" if value is not None else f"{trait}=NA"
                    for trait, value in payload["diagnostics"]["icc_2k"][dataset].items()
                ),
            ]
        )
    return "\n".join(lines) + "\n"


def icc_2k(matrix: np.ndarray) -> float | None:
    """Two-way random-effects, absolute-agreement, average-measures ICC."""
    n, k = matrix.shape
    if n < 2 or k < 2:
        return None
    grand = matrix.mean()
    row_means = matrix.mean(axis=1)
    col_means = matrix.mean(axis=0)
    ms_rows = k * np.square(row_means - grand).sum() / (n - 1)
    ms_cols = n * np.square(col_means - grand).sum() / (k - 1)
    residual = matrix - row_means[:, None] - col_means[None, :] + grand
    ms_error = np.square(residual).sum() / ((n - 1) * (k - 1))
    denominator = ms_rows + (ms_cols - ms_error) / n
    return float((ms_rows - ms_error) / denominator) if denominator else None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate and aggregate three completed Mini-IPIP observer forms."
    )
    parser.add_argument("forms", nargs=3)
    parser.add_argument(
        "--output",
        default="experiments/persona_questionnaire/observer_persona_priors.json",
    )
    parser.add_argument(
        "--rater-ids-from-filenames",
        action="store_true",
        help=(
            "Use rater_<number>.csv filenames as the effective independent IDs while "
            "preserving the IDs reported inside the immutable source forms."
        ),
    )
    args = parser.parse_args()
    paths = [Path(value).expanduser().resolve() for value in args.forms]
    reported_ids = [read_form(path)[0] for path in paths]
    effective_ids = (
        [filename_rater_id(path) for path in paths]
        if args.rater_ids_from_filenames
        else reported_ids
    )
    forms = [
        read_form(path, rater_id_override=effective_id)
        for path, effective_id in zip(paths, effective_ids)
    ]
    rater_ids = [value[0] for value in forms]
    if len(set(rater_ids)) != 3:
        raise ValueError("The three forms must have distinct rater_id values")

    rater_trait_scores: dict[tuple[str, str, str, str], float] = {}
    for rater_id, responses in forms:
        grouped: dict[tuple[str, str, str], list[float]] = defaultdict(list)
        for (dataset, speaker, item_id), response in responses.items():
            item = ITEM_BY_ID[item_id]
            grouped[(dataset, speaker, item.trait)].append(
                float(6 - response if item.reverse else response)
            )
        for (dataset, speaker, trait), values in grouped.items():
            rater_trait_scores[(rater_id, dataset, speaker, trait)] = float(
                np.mean(values)
            )

    datasets = {}
    diagnostics = {"icc_2k": {}}
    for dataset, speakers in PERSONA_ROSTER.items():
        speaker_records = {}
        diagnostics["icc_2k"][dataset] = {}
        for speaker in speakers:
            traits = {}
            per_rater = {}
            for trait in TRAIT_ORDER:
                values = [
                    rater_trait_scores[(rater_id, dataset, speaker, trait)]
                    for rater_id in rater_ids
                ]
                traits[trait] = (float(np.mean(values)) - 1.0) / 4.0
                per_rater[trait] = dict(zip(rater_ids, values))
            speaker_records[speaker] = {
                "traits": traits,
                "per_rater_mean_1_to_5": per_rater,
            }
        for trait in TRAIT_ORDER:
            matrix = np.asarray(
                [
                    [
                        rater_trait_scores[(rater_id, dataset, speaker, trait)]
                        for rater_id in rater_ids
                    ]
                    for speaker in speakers
                ]
            )
            diagnostics["icc_2k"][dataset][trait] = icc_2k(matrix)
        datasets[dataset] = {"speakers": speaker_records}

    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "instrument": "20-item Mini-IPIP converted to third-person observer form",
        "trait_order": list(TRAIT_ORDER),
        "normalization": "reverse-keyed item means mapped from [1,5] to [0,1]",
        "rater_ids": rater_ids,
        "rater_id_policy": (
            "effective IDs derived from immutable source filenames"
            if args.rater_ids_from_filenames
            else "IDs reported inside source forms"
        ),
        "source_files": [
            {
                "path": str(path),
                "sha256": sha256(path),
                "reported_rater_id": reported_id,
                "effective_rater_id": effective_id,
            }
            for path, reported_id, effective_id in zip(
                paths, reported_ids, effective_ids
            )
        ],
        "diagnostics": diagnostics,
        "datasets": datasets,
    }
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    output.with_suffix(".md").write_text(render_markdown(payload), encoding="utf-8")
    print(json.dumps({"output": str(output), "diagnostics": diagnostics}, indent=2))


if __name__ == "__main__":
    main()
