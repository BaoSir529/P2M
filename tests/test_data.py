from pathlib import Path

import torch
import pytest

from p2m.config import load_config
from p2m.data.audit import audit_iemocap
from p2m.data.iemocap import (
    load_iemocap,
    split_iemocap_by_session,
    split_iemocap_train_ids,
)
from p2m.data.datamodule import P2MDataModule, load_meld_feature_cache
from p2m.data.meld import build_meld_manifest, normalized_video_name


ROOT = Path(__file__).resolve().parents[1]
EXTERNAL_DATA_AVAILABLE = (
    (ROOT / "data/iemocap/IEMOCAP_features_raw.pkl").is_file()
    and (ROOT / "data/meld/train.json").is_file()
    and (ROOT / "data/MELD").is_dir()
    and (ROOT / "artifacts/features/meld/train/index.json").is_file()
)
pytestmark = pytest.mark.skipif(
    not EXTERNAL_DATA_AVAILABLE,
    reason="licensed datasets and extracted MELD features are not distributed",
)


def test_meld_filename_normalization():
    assert normalized_video_name("dia110utt7.mp4") == "dia110_utt7.mp4"


def test_meld_manifest_expected_counts_and_known_missing_media():
    config = load_config(ROOT / "configs/meld.yaml")
    expected = {"train": 9989, "valid": 1109, "test": 2610}
    for split, count in expected.items():
        records, _ = build_meld_manifest(config, split)
        assert len(records) == count
    valid, _ = build_meld_manifest(config, "valid")
    missing = [Path(record.video_path).name for record in valid if not record.has_video]
    assert missing == ["dia110_utt7.mp4"]


def test_iemocap_schema_split_and_no_actor_overlap():
    config = load_config(ROOT / "configs/iemocap.yaml")
    bundle = load_iemocap(config["dataset"]["pickle_path"])
    train, valid = split_iemocap_train_ids(bundle, 42, 0.1)
    assert len(train) == 108
    assert len(valid) == 12
    assert len(bundle.test_ids) == 31
    report = audit_iemocap(config)
    assert report["feature_dims"] == {"text": 100, "audio": 100, "visual": 512}
    assert report["splits"]["test"]["utterances"] == 1623
    assert report["train_test_actor_overlap"] == []


def test_iemocap_session_holdout_has_no_actor_overlap():
    config = load_config(ROOT / "configs/iemocap.yaml")
    bundle = load_iemocap(config["dataset"]["pickle_path"])
    train, valid = split_iemocap_by_session(bundle, 4)
    assert train and valid
    assert all(not conversation_id.startswith("Ses04") for conversation_id in train)
    assert all(conversation_id.startswith("Ses04") for conversation_id in valid)


def test_persona_statistics_are_train_only():
    config = load_config(ROOT / "configs/iemocap.yaml")
    data_module = P2MDataModule(config)
    data_module.setup("fit")
    before = data_module.data_info.persona_distributions.clone()
    data_module.test_dataset.samples[0]["emotion_id"] = (
        data_module.test_dataset.samples[0]["emotion_id"] + 1
    ) % data_module.data_info.num_emotions
    assert before.equal(data_module.data_info.persona_distributions)


def test_meld_persona_mask_keeps_samples_but_forces_other_fallback():
    config = load_config(ROOT / "configs/meld.yaml")
    baseline = P2MDataModule(config)
    baseline.setup("fit")
    masked_config = load_config(ROOT / "configs/meld.yaml")
    masked_config["dataset"]["persona_mask_speakers"] = ["phoebe"]
    masked = P2MDataModule(masked_config)
    masked.setup("fit")
    assert len(masked.train_dataset) == len(baseline.train_dataset)
    speaker_id = masked.data_info.speaker_names.index("phoebe")
    assert baseline.data_info.persona_valid_mask[speaker_id]
    assert not masked.data_info.persona_valid_mask[speaker_id]
    torch.testing.assert_close(
        masked.data_info.persona_distributions[speaker_id],
        baseline.data_info.persona_distributions[speaker_id],
    )
    assert masked.data_info.persona_prior_source == "history_masked"


def test_meld_known_missing_and_corrupt_media_are_exactly_masked():
    config = load_config(ROOT / "configs/meld.yaml")
    for split, sample_id in (("train", "train:125:3"), ("valid", "valid:110:7")):
        cached = load_meld_feature_cache(config, split)[sample_id]
        assert cached["modality_mask"].tolist() == [True, False, False]
        assert cached["audio_features"].count_nonzero().item() == 0
        assert cached["visual_features"].count_nonzero().item() == 0


def test_enhanced_meld_context_stays_inside_conversation():
    config = load_config(ROOT / "configs/meld.yaml")
    data_module = P2MDataModule(config, "enhanced")
    data_module.setup("fit")
    item = data_module.train_dataset[0]
    assert item["context_text_features"].shape == (5, 768)
    assert item["context_speaker_relations"].tolist()[:2] == [0, 0]
    assert item["context_speaker_relations"][2].item() == 2
    assert item["context_mask"].tolist()[:2] == [False, False]
    assert item["context_mask"][2]
    assert not item["context_modality_mask"][:2].any()


def test_advanced_meld_dialogue_tokens_are_attached():
    config = load_config(ROOT / "configs/meld.yaml")
    config["advanced"]["max_text_length"] = 32
    data_module = P2MDataModule(config, "advanced")
    data_module.setup("fit")
    item = data_module.train_dataset[0]
    assert item["dialogue_input_ids"].shape == (32,)
    assert item["dialogue_attention_mask"].dtype == torch.bool
    assert item["dialogue_target_mask"].dtype == torch.bool
    assert item["dialogue_target_mask"].any()
    assert item["context_text_features"].shape == (5, 768)
