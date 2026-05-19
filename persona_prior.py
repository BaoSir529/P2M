'Core module for persona-aware text emotion recognition.'

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn

from config import P2MConfig
from dataloader import normalize_speaker_name, read_conversations


def meld_b5_matrix() -> torch.Tensor:
    'English documentation.'
    return torch.tensor(
        [
            [-1.0, 1.0, 2.0, 0.0, -0.5, 0.0, 0.5],
            [2.0, -0.5, -1.0, 0.5, -0.5, 0.0, -1.0],
            [-1.5, 2.0, 1.0, 1.0, -1.0, 0.0, -0.5],
            [0.5, 1.5, 0.0, -2.0, 1.0, -2.0, 0.0],
            [-2.0, -1.0, 0.5, 1.5, 2.0, 1.0, 2.5],
        ],
        dtype=torch.float32,
    )


def build_dataset_b5_matrix(config: P2MConfig) -> torch.Tensor:
    'English documentation.'
    if config.dataset_name == "meld":
        return meld_b5_matrix()
    if config.dataset_name == "iemocap":
        meld_labels = ["neutral", "joy", "surprise", "anger", "sadness", "disgust", "fear"]
        meld_index = {label: i for i, label in enumerate(meld_labels)}
        base = meld_b5_matrix()
        columns = []
        for label in config.emotion_labels:
            key = label.lower()
            if key == "happy":
                columns.append(base[:, meld_index["joy"]])
            elif key == "sad":
                columns.append(base[:, meld_index["sadness"]])
            elif key == "neutral":
                columns.append(base[:, meld_index["neutral"]])
            elif key == "anger":
                columns.append(base[:, meld_index["anger"]])
            elif key == "excited":
                columns.append(0.5 * (base[:, meld_index["joy"]] + base[:, meld_index["surprise"]]))
            elif key == "frustrated":
                columns.append(0.5 * (base[:, meld_index["anger"]] + base[:, meld_index["sadness"]]))
            else:
                raise ValueError('English documentation.')
        return torch.stack(columns, dim=1)
    raise ValueError('English documentation.')


@dataclass
class PersonaPriorCache:
    'English documentation.'

    speaker_to_emotion_count: Dict[str, List[int]]
    speaker_to_emotion_frequency: Dict[str, List[float]]
    speaker_to_persona_prior: Dict[str, List[float]]
    global_mean_persona_prior: List[float]
    low_frequency_speaker_mask: Dict[str, bool]
    speaker_order: List[str]
    cache_path: str


class EmotionPersonaMapping(nn.Module):
    'English documentation.'

    def __init__(self, config: P2MConfig) -> None:
        'English documentation.'
        super().__init__()
        m0 = build_dataset_b5_matrix(config)
        if m0.shape != (config.persona_prior_dim, config.num_emotions):
            raise ValueError('English documentation.')
        self.register_buffer("m0", m0)
        self.delta_m = nn.Parameter(torch.zeros_like(m0))

    def forward(self, emotion_frequency: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        'English documentation.'
        matrix = self.m0 + self.delta_m
        raw_traits = emotion_frequency @ matrix.t()
        valid_mask = valid_mask.bool()

        if int(valid_mask.sum().item()) <= 1:
            mean = raw_traits.mean(dim=0, keepdim=True)
            std = raw_traits.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)
        else:
            valid_traits = raw_traits[valid_mask]
            mean = valid_traits.mean(dim=0, keepdim=True)
            std = valid_traits.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)

        prior = torch.sigmoid((raw_traits - mean) / std)
        if int(valid_mask.sum().item()) > 0:
            global_prior = prior[valid_mask].mean(dim=0, keepdim=True)
        else:
            global_prior = prior.mean(dim=0, keepdim=True)
        return torch.where(valid_mask.unsqueeze(-1), prior, global_prior.expand_as(prior))


class PersonaPriorTable(nn.Module):
    'English documentation.'

    def __init__(self, cache: PersonaPriorCache, config: P2MConfig) -> None:
        'English documentation.'
        super().__init__()
        self.speaker_order = cache.speaker_order
        self.speaker2id = {speaker: i for i, speaker in enumerate(self.speaker_order)}
        freq = torch.tensor([cache.speaker_to_emotion_frequency[s] for s in self.speaker_order], dtype=torch.float32)
        init_prior = torch.tensor([cache.speaker_to_persona_prior[s] for s in self.speaker_order], dtype=torch.float32)
        low_mask = torch.tensor([cache.low_frequency_speaker_mask[s] for s in self.speaker_order], dtype=torch.bool)
        valid_mask = ~low_mask
        if freq.shape != (len(self.speaker_order), config.num_emotions):
            raise ValueError('English documentation.')
        if init_prior.shape != (len(self.speaker_order), config.persona_prior_dim):
            raise ValueError('English documentation.')
        self.register_buffer("emotion_frequency", freq)
        self.register_buffer("initial_persona_prior", init_prior)
        self.register_buffer("low_frequency_mask", low_mask)
        self.register_buffer("valid_speaker_mask", valid_mask)

    def clamp_speaker_ids(self, speaker_ids: torch.Tensor) -> torch.Tensor:
        'English documentation.'
        return speaker_ids.clamp(min=0, max=len(self.speaker_order) - 1)

    def lookup(self, speaker_ids: torch.Tensor, all_speaker_values: torch.Tensor) -> torch.Tensor:
        'English documentation.'
        safe_ids = self.clamp_speaker_ids(speaker_ids)
        return all_speaker_values[safe_ids]


class PersonaPriorBuilder:
    'English documentation.'

    def __init__(self, config: P2MConfig) -> None:
        'English documentation.'
        self.config = config
        Path(config.cache_dir).mkdir(parents=True, exist_ok=True)

    def _cache_key(self, speaker_order: List[str]) -> str:
        'English documentation.'
        train_path = self.config.split_path("train")
        payload = {
            "dataset": self.config.dataset_name,
            "train_path": str(train_path.resolve()),
            "mtime": train_path.stat().st_mtime if train_path.exists() else None,
            "emotion_labels": self.config.emotion_labels,
            "speaker_order": speaker_order,
            "min_speaker_utterances": self.config.min_speaker_utterances,
            "iemocap_valid_ratio": self.config.iemocap_valid_ratio if self.config.dataset_name == "iemocap" else None,
            "seed": self.config.seed if self.config.dataset_name == "iemocap" else None,
        }
        digest = hashlib.md5(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
        return digest[:12]

    def _cache_path(self, speaker_order: List[str]) -> Path:
        'English documentation.'
        key = self._cache_key(speaker_order)
        return Path(self.config.cache_dir) / f"persona_prior_{self.config.dataset_name}_{key}.json"

    def build(self, speaker2id: Dict[str, int], force_rebuild: bool = False) -> PersonaPriorCache:
        'English documentation.'
        speaker_order = [speaker for speaker, _ in sorted(speaker2id.items(), key=lambda kv: kv[1])]
        cache_path = self._cache_path(speaker_order)
        if cache_path.exists() and not force_rebuild:
            with cache_path.open("r", encoding="utf-8") as f:
                payload = json.load(f)
            return PersonaPriorCache(**payload)

        conversations = read_conversations(self.config, "train")
        counts = {speaker: np.zeros(self.config.num_emotions, dtype=np.int64) for speaker in speaker_order}
        emotion2id = self.config.emotion2id
        unknown = self.config.unknown_speaker

        for conv in conversations:
            for utt in conv.get("conversation", []):
                speaker = normalize_speaker_name(utt.get("speaker", ""), unknown)
                if speaker not in counts:
                    speaker = unknown
                emotion = str(utt.get("emotion", "neutral")).lower()
                emotion_id = emotion2id.get(emotion, emotion2id.get("neutral", 0))
                counts[speaker][emotion_id] += 1

        frequencies: Dict[str, List[float]] = {}
        low_mask: Dict[str, bool] = {}
        for speaker in speaker_order:
            total = int(counts[speaker].sum())
            low_mask[speaker] = total < self.config.min_speaker_utterances
            if total > 0:
                frequencies[speaker] = (counts[speaker] / total).astype(float).tolist()
            else:
                frequencies[speaker] = (np.ones(self.config.num_emotions) / self.config.num_emotions).tolist()

        init_prior = self._compute_initial_prior(frequencies, low_mask, speaker_order)
        valid_priors = [init_prior[s] for s in speaker_order if not low_mask[s]]
        if valid_priors:
            global_prior = np.mean(np.asarray(valid_priors, dtype=np.float32), axis=0).astype(float).tolist()
        else:
            global_prior = np.mean(np.asarray(list(init_prior.values()), dtype=np.float32), axis=0).astype(float).tolist()

        payload = {
            "speaker_to_emotion_count": {speaker: counts[speaker].astype(int).tolist() for speaker in speaker_order},
            "speaker_to_emotion_frequency": frequencies,
            "speaker_to_persona_prior": init_prior,
            "global_mean_persona_prior": global_prior,
            "low_frequency_speaker_mask": low_mask,
            "speaker_order": speaker_order,
            "cache_path": str(cache_path),
        }
        with cache_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        return PersonaPriorCache(**payload)

    def _compute_initial_prior(
        self, frequencies: Dict[str, List[float]], low_mask: Dict[str, bool], speaker_order: List[str]
    ) -> Dict[str, List[float]]:
        'English documentation.'
        freq = torch.tensor([frequencies[s] for s in speaker_order], dtype=torch.float32)
        valid = torch.tensor([not low_mask[s] for s in speaker_order], dtype=torch.bool)
        matrix = build_dataset_b5_matrix(self.config)
        raw = freq @ matrix.t()
        if int(valid.sum().item()) <= 1:
            mean = raw.mean(dim=0, keepdim=True)
            std = raw.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)
        else:
            mean = raw[valid].mean(dim=0, keepdim=True)
            std = raw[valid].std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)
        prior = torch.sigmoid((raw - mean) / std)
        if int(valid.sum().item()) > 0:
            global_prior = prior[valid].mean(dim=0, keepdim=True)
            prior = torch.where(valid.unsqueeze(-1), prior, global_prior.expand_as(prior))
        return {speaker: prior[i].detach().cpu().tolist() for i, speaker in enumerate(speaker_order)}
