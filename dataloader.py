'Core module for persona-aware text emotion recognition.'

from __future__ import annotations

import json
import pickle
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import lightning as L
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from transformers import RobertaTokenizer

from config import P2MConfig


def read_json(path: str | Path) -> List[Dict]:
    'English documentation.'
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError('English documentation.')
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError('English documentation.')
    return data


def read_pickle_compat(path: str | Path):
    'English documentation.'
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError('English documentation.')
    with path.open("rb") as f:
        try:
            return pickle.load(f)
        except UnicodeDecodeError:
            f.seek(0)
            return pickle.load(f, encoding="latin1")


def _iemocap_speaker_name(dialog_id: str, gender: str, unknown_speaker: str) -> str:
    'English documentation.'
    session = str(dialog_id)[:5].lower()
    gender = str(gender or "").strip().lower()
    if gender not in {"m", "f"}:
        return unknown_speaker
    return f"{session}_{gender}"


def _split_iemocap_train_valid(train_dialog_ids: Sequence[str], config: P2MConfig) -> Dict[str, List[str]]:
    'English documentation.'
    dialog_ids = sorted(train_dialog_ids)
    rng = random.Random(config.seed)
    rng.shuffle(dialog_ids)
    if len(dialog_ids) <= 1 or config.iemocap_valid_ratio <= 0:
        return {"train": sorted(dialog_ids), "valid": sorted(dialog_ids)}
    valid_count = max(1, int(round(len(dialog_ids) * config.iemocap_valid_ratio)))
    valid = set(dialog_ids[:valid_count])
    train = [item for item in dialog_ids if item not in valid]
    return {"train": sorted(train), "valid": sorted(valid)}


def _validate_iemocap_payload(payload: list) -> None:
    'English documentation.'
    if not isinstance(payload, list) or len(payload) < 9:
        raise ValueError('English documentation.')
    for idx in range(7):
        if not isinstance(payload[idx], dict):
            raise ValueError('English documentation.')
    if not isinstance(payload[7], set) or not isinstance(payload[8], set):
        raise ValueError('English documentation.')


def read_iemocap_conversations(config: P2MConfig, split: str) -> List[Dict]:
    'English documentation.'
    payload = read_pickle_compat(config.iemocap_pickle_file)
    _validate_iemocap_payload(payload)
    utterance_ids, speaker_marks, emotion_ids, texts = payload[0], payload[1], payload[2], payload[6]
    official_train, official_test = payload[7], payload[8]
    train_valid = _split_iemocap_train_valid(official_train, config)
    if split == "train":
        dialog_ids = train_valid["train"]
    elif split == "valid":
        dialog_ids = train_valid["valid"]
    elif split == "test":
        dialog_ids = sorted(official_test)
    else:
        raise ValueError('English documentation.')

    conversations: List[Dict] = []
    for dialog_id in dialog_ids:
        conv = []
        for utt_id, speaker, emotion_id, text in zip(
            utterance_ids[dialog_id], speaker_marks[dialog_id], emotion_ids[dialog_id], texts[dialog_id]
        ):
            emotion_index = int(emotion_id)
            if emotion_index < 0 or emotion_index >= len(config.emotion_labels):
                emotion_index = config.emotion2id.get("neutral", 0)
            conv.append(
                {
                    "utterance_ID": str(utt_id),
                    "speaker": _iemocap_speaker_name(dialog_id, speaker, config.unknown_speaker),
                    "emotion": config.emotion_labels[emotion_index],
                    "text": str(text),
                }
            )
        conversations.append({"conversation_ID": str(dialog_id), "conversation": conv})
    return conversations


def read_conversations(config: P2MConfig, split: str) -> List[Dict]:
    'English documentation.'
    if config.dataset_name == "iemocap":
        return read_iemocap_conversations(config, split)
    return read_json(config.split_path(split))


def normalize_speaker_name(name: str, unknown_speaker: str = "other") -> str:
    'English documentation.'
    text = str(name or "").strip().lower()
    if not text:
        return unknown_speaker
    text = re.sub(r"\s+", " ", text)
    return text


def build_speaker_vocab(train_conversations: List[Dict], config: P2MConfig) -> Dict[str, int]:
    'English documentation.'
    speakers = set()
    for conv in train_conversations:
        for utt in conv.get("conversation", []):
            speakers.add(normalize_speaker_name(utt.get("speaker", ""), config.unknown_speaker))
    speakers.add(config.unknown_speaker)
    ordered = [config.unknown_speaker] + sorted(s for s in speakers if s != config.unknown_speaker)
    return {speaker: idx for idx, speaker in enumerate(ordered)}


def emotion_to_sentiment_id(emotion_label: str, config: P2MConfig) -> int:
    'English documentation.'
    emotion_label = emotion_label.lower()
    sentiment_label = config.sentiment_from_emotion.get(emotion_label, "neutral")
    return config.sentiment2id.get(sentiment_label, config.sentiment2id["neutral"])


@dataclass
class DialogueExample:
    'English documentation.'

    conv_id: str
    token_ids: torch.Tensor
    clause_cls_indices: torch.Tensor
    emotions: torch.Tensor
    sentiments: torch.Tensor
    speaker_ids: torch.Tensor
    raw_utterances: List[Dict]
    sample_weight: float


class DialogueEmotionDataset(Dataset):
    'English documentation.'

    def __init__(
        self,
        config: P2MConfig,
        split: str,
        tokenizer: RobertaTokenizer,
        speaker2id: Dict[str, int],
        raw_conversations: Optional[List[Dict]] = None,
    ) -> None:
        'English documentation.'
        self.config = config
        self.split = split
        self.tokenizer = tokenizer
        self.speaker2id = speaker2id
        self.unknown_speaker_id = speaker2id[config.unknown_speaker]
        self.emotion2id = config.emotion2id
        self.raw_conversations = raw_conversations if raw_conversations is not None else read_conversations(config, split)
        self.examples = self._load_and_process()

    def __len__(self) -> int:
        'English documentation.'
        return len(self.examples)

    def __getitem__(self, index: int) -> DialogueExample:
        'English documentation.'
        return self.examples[index]

    def _speaker_to_id(self, speaker: str) -> int:
        'English documentation.'
        normalized = normalize_speaker_name(speaker, self.config.unknown_speaker)
        return self.speaker2id.get(normalized, self.unknown_speaker_id)

    def _emotion_to_id(self, emotion: str) -> int:
        'English documentation.'
        return self.emotion2id.get(str(emotion or "").lower(), self.emotion2id.get("neutral", 0))

    def _compute_dialog_weight(self, emotion_ids: List[int]) -> float:
        'English documentation.'
        if not emotion_ids:
            return 1.0
        counts = np.bincount(np.asarray(emotion_ids), minlength=self.config.num_emotions).astype(np.float32)
        inv = 1.0 / np.sqrt(np.maximum(counts, 1.0))
        return float(np.mean(inv[np.asarray(emotion_ids)]))

    def _load_and_process(self) -> List[DialogueExample]:
        'English documentation.'
        examples: List[DialogueExample] = []
        max_seq_len = max(4, self.config.max_len)

        for conv in self.raw_conversations:
            utterances = conv.get("conversation", [])
            if not utterances:
                continue

            token_ids: List[int] = []
            cls_positions: List[int] = []
            emotions: List[int] = []
            sentiments: List[int] = []
            speaker_ids: List[int] = []
            kept_raw: List[Dict] = []

            for utt in utterances:
                text = str(utt.get("text", "")).strip()
                tokenized = self.tokenizer.tokenize(text)
                required = 2 + len(tokenized)
                remaining = max_seq_len - len(token_ids)
                if remaining <= 2:
                    break
                if required > remaining:
                    tokenized = tokenized[: remaining - 2]

                cls_positions.append(len(token_ids))
                token_ids.append(self.tokenizer.cls_token_id)
                token_ids.extend(self.tokenizer.convert_tokens_to_ids(tokenized))
                token_ids.append(self.tokenizer.sep_token_id)

                emotion_id = self._emotion_to_id(utt.get("emotion", "neutral"))
                emotions.append(emotion_id)
                sentiments.append(emotion_to_sentiment_id(self.config.emotion_labels[emotion_id], self.config))
                speaker_ids.append(self._speaker_to_id(utt.get("speaker", "")))
                kept_raw.append(utt)

            if not cls_positions:
                continue

            examples.append(
                DialogueExample(
                    conv_id=str(conv.get("conversation_ID", len(examples))),
                    token_ids=torch.tensor(token_ids, dtype=torch.long),
                    clause_cls_indices=torch.tensor(cls_positions, dtype=torch.long),
                    emotions=torch.tensor(emotions, dtype=torch.long),
                    sentiments=torch.tensor(sentiments, dtype=torch.long),
                    speaker_ids=torch.tensor(speaker_ids, dtype=torch.long),
                    raw_utterances=kept_raw,
                    sample_weight=self._compute_dialog_weight(emotions),
                )
            )

        return examples


def collate_dialogue_batch(batch: List[DialogueExample], tokenizer: RobertaTokenizer) -> Dict[str, torch.Tensor | List]:
    'English documentation.'
    lengths = [len(item.clause_cls_indices) for item in batch]
    max_t = max(lengths)

    token_ids = [item.token_ids for item in batch]
    roberta_token = pad_sequence(token_ids, batch_first=True, padding_value=tokenizer.pad_token_id)
    roberta_masks = (roberta_token != tokenizer.pad_token_id).long()
    roberta_clause = pad_sequence([item.clause_cls_indices for item in batch], batch_first=True, padding_value=0)

    emotions = torch.stack(
        [torch.cat([item.emotions, torch.full((max_t - len(item.emotions),), -1, dtype=torch.long)]) for item in batch]
    )
    sentiments = torch.stack(
        [
            torch.cat([item.sentiments, torch.full((max_t - len(item.sentiments),), -1, dtype=torch.long)])
            for item in batch
        ]
    )
    speaker_ids = torch.stack(
        [
            torch.cat([item.speaker_ids, torch.full((max_t - len(item.speaker_ids),), -1, dtype=torch.long)])
            for item in batch
        ]
    )
    mask = torch.tensor([[True] * length + [False] * (max_t - length) for length in lengths], dtype=torch.bool)

    return {
        "roberta_token": roberta_token,
        "roberta_masks": roberta_masks,
        "roberta_clause": roberta_clause,
        "emotions": emotions,
        "sentiments": sentiments,
        "speaker_ids": speaker_ids,
        "mask": mask,
        "window_len": lengths,
        "conv_id": [item.conv_id for item in batch],
        "raw_utterances": [item.raw_utterances for item in batch],
    }


class P2MDataModule(L.LightningDataModule):
    'English documentation.'

    def __init__(self, config: P2MConfig) -> None:
        'English documentation.'
        super().__init__()
        self.config = config
        self.tokenizer: Optional[RobertaTokenizer] = None
        self.speaker2id: Dict[str, int] = {}
        self.id2speaker: Dict[int, str] = {}
        self.train_raw: List[Dict] = []

    def setup(self, stage: Optional[str] = None) -> None:
        'English documentation.'
        if self.tokenizer is None:
            self.tokenizer = RobertaTokenizer.from_pretrained(
                self.config.roberta_cache_path,
                local_files_only=self.config.local_files_only,
            )

        if not self.speaker2id:
            self.train_raw = read_conversations(self.config, "train")
            self.speaker2id = build_speaker_vocab(self.train_raw, self.config)
            self.id2speaker = {idx: speaker for speaker, idx in self.speaker2id.items()}

        if stage in (None, "fit"):
            self.train_set = DialogueEmotionDataset(
                self.config, "train", self.tokenizer, self.speaker2id, raw_conversations=self.train_raw
            )
            self.val_set = DialogueEmotionDataset(self.config, "valid", self.tokenizer, self.speaker2id)

        if stage in (None, "fit", "test", "predict"):
            self.test_set = DialogueEmotionDataset(self.config, "test", self.tokenizer, self.speaker2id)

    @property
    def num_speakers(self) -> int:
        'English documentation.'
        return len(self.speaker2id)

    def train_dataloader(self) -> DataLoader:
        'English documentation.'
        weights = [item.sample_weight for item in self.train_set.examples]
        sampler = WeightedRandomSampler(weights=weights, num_samples=len(weights), replacement=True)
        return DataLoader(
            self.train_set,
            batch_size=self.config.batch_size,
            sampler=sampler,
            shuffle=False,
            num_workers=self.config.num_workers,
            collate_fn=lambda batch: collate_dialogue_batch(batch, self.tokenizer),
            pin_memory=True,
            persistent_workers=self.config.num_workers > 0,
        )

    def val_dataloader(self) -> DataLoader:
        'English documentation.'
        return DataLoader(
            self.val_set,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
            collate_fn=lambda batch: collate_dialogue_batch(batch, self.tokenizer),
            pin_memory=True,
            persistent_workers=self.config.num_workers > 0,
        )

    def test_dataloader(self) -> DataLoader:
        'English documentation.'
        return DataLoader(
            self.test_set,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
            collate_fn=lambda batch: collate_dialogue_batch(batch, self.tokenizer),
            pin_memory=True,
            persistent_workers=self.config.num_workers > 0,
        )


def count_train_emotions(conversations: Iterable[Dict], config: P2MConfig) -> Counter:
    'English documentation.'
    counter: Counter = Counter()
    valid = config.emotion2id
    for conv in conversations:
        for utt in conv.get("conversation", []):
            label = str(utt.get("emotion", "neutral")).lower()
            counter[label if label in valid else "neutral"] += 1
    return counter
