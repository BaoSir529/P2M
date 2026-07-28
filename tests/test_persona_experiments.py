import json
import csv
from pathlib import Path

import pytest
import torch

from p2m.data.persona import (
    TRAIT_ORDER,
    align_persona_priors,
    load_persona_prior_file,
)
from p2m.tools.score_persona_questionnaire import filename_rater_id, read_form
from p2m.data.persona_questionnaire import MINI_IPIP_ITEMS, PERSONA_ROSTER


def write_questionnaire(path: Path, *, declared_rater: str, response: str) -> None:
    fields = [
        "rater_id",
        "dataset",
        "speaker",
        "item_id",
        "observer_statement",
        "response_1_to_5",
        "evidence_note_optional",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for dataset, speakers in PERSONA_ROSTER.items():
            for speaker in speakers:
                for item in MINI_IPIP_ITEMS:
                    writer.writerow(
                        {
                            "rater_id": declared_rater,
                            "dataset": dataset,
                            "speaker": speaker,
                            "item_id": item.item_id,
                            "observer_statement": item.text,
                            "response_1_to_5": response,
                            "evidence_note_optional": "",
                        }
                    )


def test_external_persona_file_has_strict_trait_order_and_alignment(tmp_path):
    path = tmp_path / "priors.json"
    path.write_text(
        json.dumps(
            {
                "trait_order": list(TRAIT_ORDER),
                "datasets": {
                    "meld": {
                        "speakers": {
                            "ross": {
                                "traits": dict(zip(TRAIT_ORDER, [0.1, 0.2, 0.3, 0.4, 0.5]))
                            }
                        }
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    priors, _ = load_persona_prior_file(path, "meld")
    table, valid = align_persona_priors(["phoebe", "ross"], priors)
    assert valid.tolist() == [False, True]
    torch.testing.assert_close(table[1], torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5]))


def test_external_persona_file_rejects_trait_permutation(tmp_path):
    path = tmp_path / "priors.json"
    path.write_text(
        json.dumps(
            {
                "trait_order": list(reversed(TRAIT_ORDER)),
                "datasets": {"meld": {"speakers": {"ross": [0.5] * 5}}},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="trait order"):
        load_persona_prior_file(path, "meld")


def test_blank_questionnaire_is_rejected(tmp_path):
    path = tmp_path / "rater_01.csv"
    write_questionnaire(path, declared_rater="rater_01", response="")
    with pytest.raises(ValueError, match="Missing response"):
        read_form(path)


def test_completed_main_form_can_preserve_declared_and_use_filename_identity(tmp_path):
    path = tmp_path / "rater_02.csv"
    write_questionnaire(path, declared_rater="rater_01", response="3")
    declared, declared_responses = read_form(path)
    effective, effective_responses = read_form(
        path, rater_id_override=filename_rater_id(path)
    )
    assert declared == "rater_01"
    assert effective == "rater_02"
    assert effective_responses == declared_responses
