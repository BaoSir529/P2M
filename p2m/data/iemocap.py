from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from p2m.constants import iemocap_sentiment


@dataclass
class IemocapBundle:
    video_ids: dict
    speakers: dict
    labels: dict
    text_features: dict
    audio_features: dict
    visual_features: dict
    sentences: dict
    train_ids: set
    test_ids: set


def load_iemocap(path: str | Path) -> IemocapBundle:
    with Path(path).open("rb") as handle:
        values = pickle.load(handle, encoding="latin1")
    if not isinstance(values, (list, tuple)) or len(values) != 9:
        raise ValueError("Expected the nine-field DialogueRNN IEMOCAP pickle")
    return IemocapBundle(*values)


def split_iemocap_train_ids(bundle: IemocapBundle, seed: int = 42, validation_ratio: float = 0.1):
    keys = np.asarray(sorted(bundle.train_ids))
    permutation = np.random.default_rng(seed).permutation(len(keys))
    validation_size = max(1, int(round(len(keys) * validation_ratio)))
    valid = set(keys[permutation[:validation_size]].tolist())
    train = set(keys[permutation[validation_size:]].tolist())
    return train, valid


def split_iemocap_by_session(
    bundle: IemocapBundle, validation_session: int
) -> tuple[set[str], set[str]]:
    """Hold out one train-side session to estimate unseen-speaker generalization."""
    prefix = f"Ses{validation_session:02d}"
    valid = {conversation_id for conversation_id in bundle.train_ids if conversation_id.startswith(prefix)}
    if not valid:
        raise ValueError(f"No train conversation belongs to {prefix}")
    train = set(bundle.train_ids) - valid
    return train, valid


def actor_id(conversation_id: str, local_speaker: str) -> str:
    return f"{conversation_id[:5]}{local_speaker}"


def flatten_iemocap(bundle: IemocapBundle, conversation_ids: set[str], split: str) -> list[dict]:
    samples: list[dict] = []
    for conversation_id in sorted(conversation_ids):
        ids = bundle.video_ids[conversation_id]
        for index, utterance_id in enumerate(ids):
            emotion = int(bundle.labels[conversation_id][index])
            samples.append(
                {
                    "sample_id": f"{split}:{utterance_id}",
                    "split": split,
                    "conversation_id": f"{split}:{conversation_id}",
                    "utterance_id": index,
                    "speaker": actor_id(conversation_id, bundle.speakers[conversation_id][index]),
                    "text": bundle.sentences[conversation_id][index],
                    "emotion_id": emotion,
                    "sentiment_id": iemocap_sentiment(emotion),
                    "text_features": torch.as_tensor(bundle.text_features[conversation_id][index], dtype=torch.float32),
                    "audio_features": torch.as_tensor(bundle.audio_features[conversation_id][index], dtype=torch.float32),
                    "visual_features": torch.as_tensor(bundle.visual_features[conversation_id][index], dtype=torch.float32),
                    "modality_mask": torch.ones(3, dtype=torch.bool),
                }
            )
    return samples
