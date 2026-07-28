from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from p2m.constants import MELD_EMOTION_TO_ID, SENTIMENT_TO_ID
from p2m.data.common import UtteranceRecord

SPLIT_FILES = {
    "train": ("train.json", "train", "train_sent_emo.csv"),
    "valid": ("valid.json", "dev", "dev_sent_emo.csv"),
    "test": ("test.json", "test", "test_sent_emo.csv"),
}


def normalize_speaker(value: str) -> str:
    return " ".join(value.strip().lower().split())


def normalized_video_name(value: str) -> str:
    return re.sub(r"^dia(\d+)utt(\d+)\.mp4$", r"dia\1_utt\2.mp4", value)


def _csv_rows(path: Path) -> dict[tuple[int, int], dict[str, str]]:
    with path.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return {(int(row["Dialogue_ID"]), int(row["Utterance_ID"])): row for row in rows}


def build_meld_manifest(config: dict, split: str) -> tuple[list[UtteranceRecord], list[str]]:
    if split not in SPLIT_FILES:
        raise ValueError(f"Unsupported MELD split: {split}")
    json_name, media_dir, csv_name = SPLIT_FILES[split]
    dataset_cfg = config["dataset"]
    metadata_root = Path(dataset_cfg["metadata_root"])
    raw_root = Path(dataset_cfg["raw_root"])
    with (metadata_root / json_name).open("r", encoding="utf-8") as handle:
        conversations = json.load(handle)
    csv_by_id = _csv_rows(raw_root / csv_name)
    records: list[UtteranceRecord] = []
    warnings: list[str] = []
    for conversation in conversations:
        conversation_id = int(conversation["conversation_ID"])
        for utterance in conversation["conversation"]:
            utterance_id = int(utterance["utterance_ID"])
            key = (conversation_id, utterance_id)
            if key not in csv_by_id:
                raise ValueError(f"Missing CSV row for {split} dialogue/utterance {key}")
            csv_row = csv_by_id[key]
            emotion = utterance["emotion"].strip().lower()
            csv_emotion = csv_row["Emotion"].strip().lower()
            if emotion != csv_emotion:
                raise ValueError(f"Emotion mismatch for {split} {key}: {emotion} != {csv_emotion}")
            speaker = normalize_speaker(utterance["speaker"])
            csv_speaker = normalize_speaker(csv_row["Speaker"])
            if speaker != csv_speaker:
                warnings.append(f"speaker mismatch {split} {key}: {speaker!r} != {csv_speaker!r}")
            video_path = raw_root / media_dir / normalized_video_name(utterance["video_name"])
            has_media = video_path.is_file()
            records.append(
                UtteranceRecord(
                    sample_id=f"{split}:{conversation_id}:{utterance_id}",
                    split=split,
                    conversation_id=f"{split}:{conversation_id}",
                    utterance_id=utterance_id,
                    speaker=speaker,
                    text=utterance["text"],
                    emotion_id=MELD_EMOTION_TO_ID[emotion],
                    sentiment_id=SENTIMENT_TO_ID[csv_row["Sentiment"].strip().lower()],
                    video_path=str(video_path),
                    has_audio=has_media,
                    has_video=has_media,
                )
            )
    return records, warnings
