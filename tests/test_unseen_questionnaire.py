import csv

import torch

from p2m.tools.prepare_unseen_questionnaire import HUMAN_SPEAKERS, write_forms
from p2m.tools.score_unseen_questionnaire import aggregate_unseen_forms
from p2m.tools.unseen_speaker_persona import apply_persona_condition


def test_unseen_questionnaire_forms_are_distinct_and_complete(tmp_path):
    paths = write_forms(tmp_path)
    assert [path.name for path in paths] == [
        "rater_01.csv",
        "rater_02.csv",
        "rater_03.csv",
    ]
    for index, path in enumerate(paths, start=1):
        with path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == len(HUMAN_SPEAKERS) * 20 == 140
        assert {row["rater_id"] for row in rows} == {f"rater_{index:02d}"}
        assert tuple(dict.fromkeys(row["speaker"] for row in rows)) == HUMAN_SPEAKERS
        assert all(row["response_1_to_5"] == "" for row in rows)
        assert all(row["evidence_note_optional"] == "" for row in rows)
        assert {(row["speaker"], int(row["item_id"])) for row in rows} == {
            (speaker, item_id)
            for speaker in HUMAN_SPEAKERS
            for item_id in range(1, 21)
        }


def test_completed_unseen_forms_use_audited_filename_identity(tmp_path):
    paths = write_forms(tmp_path)
    for path in paths:
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = reader.fieldnames
            rows = list(reader)
        for row in rows:
            # Reproduce the returned forms' known copy/paste identity issue.
            row["rater_id"] = "rater_01"
            row["response_1_to_5"] = "3"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    payload = aggregate_unseen_forms(paths)
    assert payload["rater_ids"] == ["rater_01", "rater_02", "rater_03"]
    assert [
        record["identity_corrected_from_filename"]
        for record in payload["source_files"]
    ] == [False, True, True]
    assert set(payload["datasets"]["meld"]["speakers"]) == set(HUMAN_SPEAKERS)
    for record in payload["datasets"]["meld"]["speakers"].values():
        assert record["traits"] == {
            "openness": 0.5,
            "conscientiousness": 0.5,
            "extraversion": 0.5,
            "agreeableness": 0.5,
            "neuroticism": 0.5,
        }


def test_observer_condition_overrides_humans_but_keeps_tape_on_other():
    sample_ids = ["human", "tape", "known"]
    metadata = {
        "human": {"speaker": "mrs. bing"},
        "tape": {"speaker": "hypnosis tape"},
        "known": {"speaker": "ross"},
    }
    selected = {"mrs. bing", "hypnosis tape"}
    observer = {"mrs. bing": torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5])}
    oracle = {
        "mrs. bing": torch.tensor([1.0, 0.0, 0.0]),
        "hypnosis tape": torch.tensor([0.0, 1.0, 0.0]),
    }

    observer_batch = {}
    apply_persona_condition(
        observer_batch,
        sample_ids,
        metadata,
        selected,
        oracle,
        observer,
        "observer_b5",
        3,
    )
    assert observer_batch["persona_override_mask"].tolist() == [True, False, False]
    torch.testing.assert_close(observer_batch["persona_prior_override"][0], observer["mrs. bing"])
    torch.testing.assert_close(
        observer_batch["persona_prior_override"][1], torch.zeros(5)
    )

    oracle_batch = {}
    apply_persona_condition(
        oracle_batch,
        sample_ids,
        metadata,
        selected,
        oracle,
        observer,
        "oracle_history",
        3,
    )
    assert oracle_batch["persona_override_mask"].tolist() == [True, True, False]
    torch.testing.assert_close(
        oracle_batch["persona_emotion_distribution"][1], oracle["hypnosis tape"]
    )

    other_batch = {"sentinel": torch.tensor(1)}
    apply_persona_condition(
        other_batch,
        sample_ids,
        metadata,
        selected,
        oracle,
        observer,
        "other",
        3,
    )
    assert set(other_batch) == {"sentinel"}
