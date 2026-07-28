from __future__ import annotations

import argparse
import csv
from pathlib import Path

from p2m.data.persona_questionnaire import (
    MINI_IPIP_ITEMS,
    PERSONA_ROSTER,
    QUESTIONNAIRE_SOURCES,
)


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare three independent observer Mini-IPIP rating forms."
    )
    parser.add_argument(
        "--output-root",
        default="experiments/persona_questionnaire",
        help="Output directory (relative paths are resolved from the current directory).",
    )
    parser.add_argument("--num-raters", type=int, default=3)
    args = parser.parse_args()
    if args.num_raters != 3:
        raise ValueError("The preregistered experiment requires exactly three raters")

    root = Path(args.output_root).expanduser().resolve()
    forms = root / "forms"
    form_fields = [
        "rater_id",
        "dataset",
        "speaker",
        "item_id",
        "observer_statement",
        "response_1_to_5",
        "evidence_note_optional",
    ]
    for rater_index in range(1, args.num_raters + 1):
        rater_id = f"rater_{rater_index:02d}"
        rows = []
        for dataset, speakers in PERSONA_ROSTER.items():
            for speaker in speakers:
                for item in MINI_IPIP_ITEMS:
                    rows.append(
                        {
                            "rater_id": rater_id,
                            "dataset": dataset,
                            "speaker": speaker,
                            "item_id": item.item_id,
                            "observer_statement": item.text,
                            "response_1_to_5": "",
                            "evidence_note_optional": "",
                        }
                    )
        write_csv(forms / f"{rater_id}.csv", form_fields, rows)

    write_csv(
        root / "scoring_key.csv",
        ["item_id", "trait", "reverse_scored", "observer_statement"],
        [
            {
                "item_id": item.item_id,
                "trait": item.trait,
                "reverse_scored": int(item.reverse),
                "observer_statement": item.text,
            }
            for item in MINI_IPIP_ITEMS
        ],
    )
    write_csv(
        root / "character_roster.csv",
        ["dataset", "speaker", "rating_target"],
        [
            {
                "dataset": dataset,
                "speaker": speaker,
                "rating_target": (
                    "fictional Friends character across the complete series"
                    if dataset == "meld"
                    else "persona portrayed in this IEMOCAP participant's recorded dialogues; not the actor's private personality"
                ),
            }
            for dataset, speakers in PERSONA_ROSTER.items()
            for speaker in speakers
        ],
    )
    source_lines = "\n".join(f"- {url}" for url in QUESTIONNAIRE_SOURCES)
    instructions = f"""# Persona observer-rating instructions

## Scope

Three raters independently complete the 20-item Mini-IPIP observer form for the six main MELD characters and the ten IEMOCAP portrayed speakers. Do not discuss ratings until all three CSV files are frozen.

For MELD, rate the stable fictional character shown across the complete *Friends* series. For IEMOCAP, rate only the recurring persona expressed in that participant's recorded acted/improvised dialogues; do not claim to measure the private personality of the human actor.

## Response scale

- 1: very inaccurate
- 2: moderately inaccurate
- 3: neither accurate nor inaccurate / insufficient evidence
- 4: moderately accurate
- 5: very accurate

Fill only `response_1_to_5` and, where helpful, `evidence_note_optional`. Do not inspect `scoring_key.csv` before submission. Preserve each submitted file and its timestamp; the scoring program records SHA-256 hashes.

## Independence and eligibility

Each rater should have watched the complete *Friends* series and be familiar with both MELD and IEMOCAP. Ratings must be completed by the named human rater. AI-generated or author-invented values cannot be described as independent expert annotations.

## Instrument sources

The items are the public-domain Mini-IPIP scoring set, converted to third-person observer form following IPIP guidance:

{source_lines}
"""
    (root / "INSTRUCTIONS.md").write_text(instructions, encoding="utf-8")
    print(f"Prepared {args.num_raters} forms under {root}")


if __name__ == "__main__":
    main()
