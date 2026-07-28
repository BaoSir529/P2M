from __future__ import annotations

import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from transformers import AutoTokenizer

from p2m.data.iemocap import (
    flatten_iemocap,
    load_iemocap,
    split_iemocap_by_session,
    split_iemocap_train_ids,
)
from p2m.data.meld import build_meld_manifest
from p2m.data.persona import align_persona_priors, load_persona_prior_file

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


@dataclass
class DataInfo:
    dataset_name: str
    feature_dims: tuple[int, int, int]
    num_emotions: int
    num_sentiments: int
    speaker_names: list[str]
    persona_distributions: torch.Tensor
    persona_valid_mask: torch.Tensor
    emotion_counts: torch.Tensor
    external_persona_priors: torch.Tensor | None = None
    persona_prior_source: str = "history"

    @property
    def num_speakers(self) -> int:
        return len(self.speaker_names)


class FlatFeatureDataset(Dataset):
    def __init__(
        self,
        samples: list[dict],
        speaker_to_id: dict[str, int],
        conversation_to_id: dict[str, int],
        context_window: int = 0,
    ):
        self.samples = samples
        self.speaker_to_id = speaker_to_id
        self.conversation_to_id = conversation_to_id
        self.context_window = context_window
        self.context_indices: list[list[int | None]] = []
        if context_window:
            conversations: dict[str, list[int]] = defaultdict(list)
            for sample_index, sample in enumerate(samples):
                conversations[sample["conversation_id"]].append(sample_index)
            positions = {
                sample_index: (indices, position)
                for indices in conversations.values()
                for position, sample_index in enumerate(indices)
            }
            for sample_index in range(len(samples)):
                indices, position = positions[sample_index]
                self.context_indices.append(
                    [
                        indices[offset] if 0 <= offset < len(indices) else None
                        for offset in range(position - context_window, position + context_window + 1)
                    ]
                )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        sample = self.samples[index]
        item = {
            "sample_id": sample["sample_id"],
            "text_features": sample["text_features"],
            "audio_features": sample["audio_features"],
            "visual_features": sample["visual_features"],
            "modality_mask": sample["modality_mask"],
            "emotion_labels": torch.tensor(sample["emotion_id"], dtype=torch.long),
            "sentiment_labels": torch.tensor(sample["sentiment_id"], dtype=torch.long),
            "speaker_ids": torch.tensor(self.speaker_to_id.get(sample["speaker"], -1), dtype=torch.long),
            "conversation_ids": torch.tensor(self.conversation_to_id[sample["conversation_id"]], dtype=torch.long),
            "utterance_mask": torch.tensor(True),
        }
        for key in (
            "dialogue_input_ids",
            "dialogue_attention_mask",
            "dialogue_target_mask",
        ):
            if key in sample:
                item[key] = sample[key]
        if self.context_window:
            context = self.context_indices[index]
            item["context_mask"] = torch.tensor([value is not None for value in context], dtype=torch.bool)
            item["context_speaker_relations"] = torch.tensor(
                [
                    0
                    if value is None
                    else (2 if self.samples[value]["speaker"] == sample["speaker"] else 1)
                    for value in context
                ],
                dtype=torch.long,
            )
            item["context_modality_mask"] = torch.stack(
                [
                    self.samples[value]["modality_mask"]
                    if value is not None
                    else torch.zeros(3, dtype=torch.bool)
                    for value in context
                ]
            )
            for modality in ("text", "audio", "visual"):
                key = f"{modality}_features"
                item[f"context_{key}"] = torch.stack(
                    [
                        self.samples[value][key]
                        if value is not None
                        else torch.zeros_like(sample[key])
                        for value in context
                    ]
                )
        return item


def collate_flat(batch: list[dict]) -> dict:
    return {
        "sample_id": [sample["sample_id"] for sample in batch],
        **{
            key: torch.stack([sample[key] for sample in batch])
            for key in batch[0]
            if key != "sample_id"
        },
    }


def load_meld_feature_cache(config: dict, split: str) -> dict[str, dict]:
    split_root = Path(config["dataset"]["feature_root"]) / split
    index_path = split_root / "index.json"
    if not index_path.is_file():
        raise FileNotFoundError(
            f"Missing MELD feature index {index_path}. Run python -m p2m.features.extract_meld first."
        )
    import json

    with index_path.open("r", encoding="utf-8") as handle:
        index = json.load(handle)
    cache: dict[str, dict] = {}
    for shard in index["shards"]:
        payload = torch.load(shard["path"], map_location="cpu", weights_only=False)
        for row, sample_id in enumerate(payload["sample_ids"]):
            cache[sample_id] = {
                "text_features": payload["text_features"][row].float(),
                "audio_features": payload["audio_features"][row].float(),
                "visual_features": payload["visual_features"][row].float(),
                "modality_mask": payload["modality_mask"][row].bool(),
            }
    return cache


def meld_samples(config: dict, split: str) -> list[dict]:
    records, _ = build_meld_manifest(config, split)
    cache = load_meld_feature_cache(config, split)
    missing = [record.sample_id for record in records if record.sample_id not in cache]
    if missing:
        raise ValueError(f"Feature cache is missing {len(missing)} MELD samples; first={missing[0]}")
    samples = []
    for record in records:
        sample = record.to_dict()
        sample.update(cache[record.sample_id])
        samples.append(sample)
    return samples


def normalize_feature_samples(
    train_samples: list[dict],
    valid_samples: list[dict],
    test_samples: list[dict],
    mode: str,
) -> None:
    """Normalize legacy features without reading labels from validation or test."""
    if mode == "none":
        return
    modalities = ("text_features", "audio_features", "visual_features")

    def apply_group(samples: list[dict]) -> None:
        for key in modalities:
            values = torch.stack([sample[key] for sample in samples])
            mean = values.mean(dim=0)
            std = values.std(dim=0, unbiased=False).clamp_min(1e-5)
            for sample in samples:
                sample[key] = (sample[key] - mean) / std

    if mode == "global":
        statistics = {}
        for key in modalities:
            values = torch.stack([sample[key] for sample in train_samples])
            statistics[key] = (
                values.mean(dim=0),
                values.std(dim=0, unbiased=False).clamp_min(1e-5),
            )
        for sample in train_samples + valid_samples + test_samples:
            for key, (mean, std) in statistics.items():
                sample[key] = (sample[key] - mean) / std
        return
    if mode not in ("session", "conversation"):
        raise ValueError(f"Unknown feature normalization mode: {mode}")
    for split_samples in (train_samples, valid_samples, test_samples):
        groups: dict[str, list[dict]] = defaultdict(list)
        for sample in split_samples:
            group = (
                sample["speaker"][:5]
                if mode == "session"
                else sample["conversation_id"]
            )
            groups[group].append(sample)
        for samples in groups.values():
            apply_group(samples)


def disable_modalities(samples: list[dict], names: list[str]) -> None:
    """Mask configured modalities while preserving the cached feature tensors."""
    indices = {"text": 0, "audio": 1, "visual": 2}
    unknown = sorted(set(names) - set(indices))
    if unknown:
        raise ValueError(f"Unknown disabled modalities: {unknown}")
    for sample in samples:
        for name in names:
            sample["modality_mask"][indices[name]] = False
        if not sample["modality_mask"].any():
            raise ValueError("At least one modality must remain enabled")


def add_dialogue_tokens(
    samples: list[dict],
    tokenizer,
    context_window: int,
    max_length: int,
    context_order: str = "chronological",
    speaker_style: str = "actual",
) -> None:
    """Attach target-first dialogue tokens without crossing conversation boundaries."""
    conversations: dict[str, list[int]] = defaultdict(list)
    for index, sample in enumerate(samples):
        conversations[sample["conversation_id"]].append(index)
    texts: list[str] = [""] * len(samples)
    separator = tokenizer.sep_token or "</s>"
    for indices in conversations.values():
        for position, sample_index in enumerate(indices):
            target = samples[sample_index]
            target_speaker = "SELF" if speaker_style == "relative" else target["speaker"]
            pieces = [f"TARGET {target_speaker}: {target['text']}"]
            start = max(0, position - context_window)
            end = min(len(indices), position + context_window + 1)
            neighbor_positions = [
                neighbor_position
                for neighbor_position in range(start, end)
                if neighbor_position != position
            ]
            if context_order == "distance":
                neighbor_positions.sort(
                    key=lambda neighbor_position: (
                        abs(neighbor_position - position),
                        neighbor_position > position,
                    )
                )
            for neighbor_position in neighbor_positions:
                if neighbor_position == position:
                    continue
                neighbor = samples[indices[neighbor_position]]
                relation = "BEFORE" if neighbor_position < position else "AFTER"
                distance = abs(neighbor_position - position)
                neighbor_speaker = (
                    ("SELF" if neighbor["speaker"] == target["speaker"] else "OTHER")
                    if speaker_style == "relative"
                    else neighbor["speaker"]
                )
                pieces.append(
                    f"{relation}_{distance} {neighbor_speaker}: {neighbor['text']}"
                )
            texts[sample_index] = f" {separator} ".join(pieces)
    encoded = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_attention_mask=True,
        return_tensors="pt",
    )
    for index, sample in enumerate(samples):
        sample["dialogue_input_ids"] = encoded["input_ids"][index]
        sample["dialogue_attention_mask"] = encoded["attention_mask"][index].bool()
        valid_positions = torch.arange(max_length) < encoded["attention_mask"][index].sum()
        separators = (encoded["input_ids"][index] == tokenizer.sep_token_id).nonzero().flatten()
        first_separator = int(separators[0]) if len(separators) else int(valid_positions.sum())
        target_mask = valid_positions & (torch.arange(max_length) > 0)
        target_mask &= torch.arange(max_length) < first_separator
        sample["dialogue_target_mask"] = target_mask


class P2MDataModule(pl.LightningDataModule):
    def __init__(self, config: dict, variant: str = "full"):
        super().__init__()
        self.config = config
        self.dataset_cfg = config["dataset"]
        self.training_cfg = config["training"]
        self.variant = variant
        self.train_dataset: FlatFeatureDataset | None = None
        self.valid_dataset: FlatFeatureDataset | None = None
        self.test_dataset: FlatFeatureDataset | None = None
        self.data_info: DataInfo | None = None
        self._is_setup = False

    def setup(self, stage: str | None = None) -> None:
        if self._is_setup:
            return
        name = self.dataset_cfg["name"]
        if name == "iemocap":
            bundle = load_iemocap(self.dataset_cfg["pickle_path"])
            validation_session = self.dataset_cfg.get("validation_session")
            if validation_session is not None:
                train_ids, valid_ids = split_iemocap_by_session(
                    bundle, int(validation_session)
                )
            else:
                train_ids, valid_ids = split_iemocap_train_ids(
                    bundle,
                    self.dataset_cfg.get("split_seed", 42),
                    self.dataset_cfg.get("validation_ratio", 0.1),
                )
            train_samples = flatten_iemocap(bundle, train_ids, "train")
            valid_samples = flatten_iemocap(bundle, valid_ids, "valid")
            test_samples = flatten_iemocap(bundle, set(bundle.test_ids), "test")
        elif name == "meld":
            train_samples = meld_samples(self.config, "train")
            valid_samples = meld_samples(self.config, "valid")
            test_samples = meld_samples(self.config, "test")
        else:
            raise ValueError(f"Unsupported dataset: {name}")

        normalize_feature_samples(
            train_samples,
            valid_samples,
            test_samples,
            str(self.dataset_cfg.get("feature_normalization", "none")),
        )
        disabled_modalities = list(self.dataset_cfg.get("disabled_modalities", []))
        if disabled_modalities:
            for samples in (train_samples, valid_samples, test_samples):
                disable_modalities(samples, disabled_modalities)
        variant_config = self.config.get(self.variant, {})
        test_disabled_modalities = list(
            variant_config.get("test_disabled_modalities", [])
        )
        if test_disabled_modalities:
            disable_modalities(test_samples, test_disabled_modalities)

        speaker_names = sorted({sample["speaker"] for sample in train_samples})
        speaker_to_id = {speaker: index for index, speaker in enumerate(speaker_names)}
        all_samples = train_samples + valid_samples + test_samples
        conversation_names = sorted({sample["conversation_id"] for sample in all_samples})
        conversation_to_id = {conversation: index for index, conversation in enumerate(conversation_names)}
        distributions, valid_mask = self._persona_statistics(
            train_samples,
            speaker_to_id,
            int(self.dataset_cfg.get("min_persona_utterances", 10)),
            int(self.dataset_cfg["num_emotions"]),
        )
        external_persona_priors = None
        persona_prior_source = "history"
        persona_prior_path = self.dataset_cfg.get("persona_prior_path")
        if persona_prior_path:
            external_by_speaker, _ = load_persona_prior_file(
                persona_prior_path, name
            )
            external_persona_priors, valid_mask = align_persona_priors(
                speaker_names, external_by_speaker
            )
            persona_prior_source = "questionnaire"
        persona_mask_speakers = self.dataset_cfg.get("persona_mask_speakers", [])
        if isinstance(persona_mask_speakers, str):
            raise ValueError("dataset.persona_mask_speakers must be a list of speakers")
        persona_mask_speakers = [
            " ".join(str(speaker).strip().lower().split())
            for speaker in persona_mask_speakers
        ]
        if len(set(persona_mask_speakers)) != len(persona_mask_speakers):
            raise ValueError("dataset.persona_mask_speakers must not contain duplicates")
        for speaker in persona_mask_speakers:
            if speaker not in speaker_to_id:
                raise ValueError(
                    f"Cannot mask unknown training speaker {speaker!r}; "
                    f"available speakers={speaker_names}"
                )
            speaker_id = speaker_to_id[speaker]
            if not bool(valid_mask[speaker_id]):
                raise ValueError(
                    f"Cannot mask speaker {speaker!r}: it has no valid Persona prior"
                )
            valid_mask[speaker_id] = False
        if persona_mask_speakers:
            if not valid_mask.any():
                raise ValueError("Persona masking removed every valid training speaker")
            persona_prior_source = f"{persona_prior_source}_masked"
        contextual_variant = self.variant in ("enhanced", "advanced")
        active_config = (
            self.config.get("advanced", {})
            if self.variant == "advanced"
            else self.config.get("enhanced", {})
        )
        if self.variant == "advanced":
            tokenizer_path = active_config.get("text_model_path") or self.config.get(
                "models", {}
            ).get("roberta")
            if not tokenizer_path:
                raise ValueError("advanced.text_model_path is required")
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
            for samples in (train_samples, valid_samples, test_samples):
                add_dialogue_tokens(
                    samples,
                    tokenizer,
                    int(active_config.get("text_context_window", 4)),
                    int(active_config.get("max_text_length", 256)),
                    str(active_config.get("text_context_order", "chronological")),
                    str(active_config.get("text_speaker_style", "actual")),
                )
        context_window = (
            int(active_config.get("context_window", 0))
            if contextual_variant
            else 0
        )
        self.train_dataset = FlatFeatureDataset(
            train_samples, speaker_to_id, conversation_to_id, context_window
        )
        self.valid_dataset = FlatFeatureDataset(
            valid_samples, speaker_to_id, conversation_to_id, context_window
        )
        self.test_dataset = FlatFeatureDataset(
            test_samples, speaker_to_id, conversation_to_id, context_window
        )
        emotion_counts = torch.bincount(
            torch.tensor([sample["emotion_id"] for sample in train_samples]),
            minlength=int(self.dataset_cfg["num_emotions"]),
        ).float()
        self.data_info = DataInfo(
            dataset_name=name,
            feature_dims=tuple(self.dataset_cfg["feature_dims"]),
            num_emotions=int(self.dataset_cfg["num_emotions"]),
            num_sentiments=int(self.dataset_cfg["num_sentiments"]),
            speaker_names=speaker_names,
            persona_distributions=distributions,
            persona_valid_mask=valid_mask,
            emotion_counts=emotion_counts,
            external_persona_priors=external_persona_priors,
            persona_prior_source=persona_prior_source,
        )
        self._is_setup = True

    @staticmethod
    def _persona_statistics(samples, speaker_to_id, minimum: int, num_emotions: int):
        counts = torch.zeros(len(speaker_to_id), num_emotions, dtype=torch.float32)
        totals = Counter()
        for sample in samples:
            speaker_id = speaker_to_id[sample["speaker"]]
            counts[speaker_id, int(sample["emotion_id"])] += 1
            totals[speaker_id] += 1
        valid = torch.tensor([totals[index] >= minimum for index in range(len(speaker_to_id))], dtype=torch.bool)
        distributions = counts / counts.sum(dim=1, keepdim=True).clamp_min(1)
        if not valid.any():
            raise ValueError("No speaker satisfies min_persona_utterances")
        return distributions, valid

    def _loader(self, dataset, shuffle: bool) -> DataLoader:
        sampler = None
        if shuffle and self.variant in ("enhanced", "advanced"):
            active_config = self.config.get(self.variant, {})
            power = float(active_config.get("sampler_power", 0.0))
            if power > 0:
                counts = torch.bincount(
                    torch.tensor([sample["emotion_id"] for sample in dataset.samples]),
                    minlength=int(self.dataset_cfg["num_emotions"]),
                ).float()
                weights = torch.tensor(
                    [
                        counts[int(sample["emotion_id"])].pow(-power).item()
                        for sample in dataset.samples
                    ],
                    dtype=torch.double,
                )
                sampler = WeightedRandomSampler(weights, num_samples=len(dataset), replacement=True)
        return DataLoader(
            dataset,
            batch_size=int(self.training_cfg["batch_size"]),
            shuffle=shuffle and sampler is None,
            sampler=sampler,
            num_workers=int(self.training_cfg.get("num_workers", 0)),
            collate_fn=collate_flat,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=int(self.training_cfg.get("num_workers", 0)) > 0,
        )

    def train_dataloader(self) -> DataLoader:
        return self._loader(self.train_dataset, True)

    def val_dataloader(self) -> DataLoader:
        return self._loader(self.valid_dataset, False)

    def test_dataloader(self) -> DataLoader:
        return self._loader(self.test_dataset, False)
