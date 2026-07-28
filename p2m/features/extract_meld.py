from __future__ import annotations

import argparse
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path

import av
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from torchvision.models import resnet18
from transformers import AutoFeatureExtractor, AutoModel, AutoTokenizer, HubertModel

from p2m.config import load_config
from p2m.data.common import write_json
from p2m.data.meld import build_meld_manifest


def sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _autocast(device: torch.device):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


class MeldFeatureExtractor:
    def __init__(self, config: dict, device: str | None = None):
        self.config = config
        feature_cfg = config["features"]
        model_cfg = config["models"]
        requested_device = device or feature_cfg.get("device", "auto")
        if requested_device == "auto" and torch.cuda.is_available():
            free_memory = [torch.cuda.mem_get_info(index)[0] for index in range(torch.cuda.device_count())]
            requested_device = f"cuda:{int(np.argmax(free_memory))}"
        elif requested_device == "auto":
            requested_device = "cpu"
        self.device = torch.device(requested_device if torch.cuda.is_available() else "cpu")
        print(f"Using feature extraction device: {self.device}", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(model_cfg["roberta"], local_files_only=True)
        self.text_model = AutoModel.from_pretrained(model_cfg["roberta"], local_files_only=True).eval().to(self.device)
        self.audio_processor = AutoFeatureExtractor.from_pretrained(model_cfg["hubert"], local_files_only=True)
        self.audio_model = HubertModel.from_pretrained(model_cfg["hubert"], local_files_only=True).eval().to(self.device)
        state = torch.load(model_cfg["resnet18"], map_location="cpu", weights_only=True)
        visual_model = resnet18()
        visual_model.load_state_dict(state, strict=True)
        visual_model.fc = torch.nn.Identity()
        self.visual_model = visual_model.eval().to(self.device)
        self.visual_transform = transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )
        self.max_text_length = int(feature_cfg["max_text_length"])
        self.text_batch_size = int(feature_cfg["text_batch_size"])
        self.audio_batch_size = int(feature_cfg.get("audio_batch_size", 16))
        self.visual_batch_size = int(feature_cfg.get("visual_batch_size", 64))
        self.media_batch_size = int(feature_cfg.get("media_batch_size", 32))
        self.num_video_frames = int(feature_cfg["num_video_frames"])
        self.sample_rate = int(feature_cfg["audio_sample_rate"])
        self.max_audio_samples = int(feature_cfg["max_audio_seconds"] * self.sample_rate)
        self.signature = self._signature()

    def _signature(self) -> dict:
        model_cfg = self.config["models"]
        files = {
            "roberta": Path(model_cfg["roberta"]) / "pytorch_model.bin",
            "hubert": Path(model_cfg["hubert"]) / "pytorch_model.bin",
            "resnet18": Path(model_cfg["resnet18"]),
        }
        return {
            "model_hashes": {name: sha256_file(path) for name, path in files.items()},
            "feature_config": self.config["features"],
            "feature_dims": self.config["dataset"]["feature_dims"],
        }

    @torch.inference_mode()
    def encode_text(self, texts: list[str]) -> torch.Tensor:
        outputs = []
        for start in range(0, len(texts), self.text_batch_size):
            tokens = self.tokenizer(
                texts[start : start + self.text_batch_size],
                padding=True,
                truncation=True,
                max_length=self.max_text_length,
                return_tensors="pt",
            )
            tokens = {name: value.to(self.device) for name, value in tokens.items()}
            with _autocast(self.device):
                hidden = self.text_model(**tokens).last_hidden_state[:, 0]
            outputs.append(hidden.float().cpu())
        return torch.cat(outputs, dim=0)

    def decode_audio(self, video_path: str) -> torch.Tensor | None:
        chunks: list[torch.Tensor] = []
        try:
            with av.open(video_path) as container:
                if not container.streams.audio:
                    return None
                resampler = av.AudioResampler(format="fltp", layout="mono", rate=self.sample_rate)
                for frame in container.decode(audio=0):
                    for resampled in resampler.resample(frame):
                        array = np.asarray(resampled.to_ndarray(), dtype=np.float32).reshape(-1)
                        if array.size:
                            chunks.append(torch.from_numpy(array.copy()))
                for resampled in resampler.resample(None):
                    array = np.asarray(resampled.to_ndarray(), dtype=np.float32).reshape(-1)
                    if array.size:
                        chunks.append(torch.from_numpy(array.copy()))
        except Exception:
            return None
        return torch.cat(chunks) if chunks else None

    @torch.inference_mode()
    def encode_audio(self, waveform: torch.Tensor | None) -> torch.Tensor:
        return self.encode_audio_batch([waveform])[0]

    @torch.inference_mode()
    def encode_audio_batch(self, waveforms: list[torch.Tensor | None]) -> torch.Tensor:
        output = torch.zeros(len(waveforms), 768, dtype=torch.float32)
        total_weights = torch.zeros(len(waveforms), dtype=torch.float32)
        chunks: list[tuple[int, torch.Tensor]] = []
        for sample_index, waveform in enumerate(waveforms):
            if waveform is not None and waveform.numel():
                chunks.extend((sample_index, chunk) for chunk in waveform.split(self.max_audio_samples))
        for start in range(0, len(chunks), self.audio_batch_size):
            subset = chunks[start : start + self.audio_batch_size]
            inputs = self.audio_processor(
                [chunk.numpy() for _, chunk in subset],
                sampling_rate=self.sample_rate,
                padding=True,
                return_tensors="pt",
                return_attention_mask=True,
            )
            input_values = inputs["input_values"].to(self.device)
            attention_mask = inputs.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(self.device)
            with _autocast(self.device):
                hidden = self.audio_model(input_values=input_values, attention_mask=attention_mask).last_hidden_state
            if attention_mask is not None:
                feature_mask = self.audio_model._get_feature_vector_attention_mask(hidden.shape[1], attention_mask)
                denominator = feature_mask.sum(dim=1, keepdim=True).clamp_min(1)
                value = (hidden * feature_mask.unsqueeze(-1)).sum(dim=1) / denominator
                chunk_weights = denominator[:, 0].float().cpu()
            else:
                value = hidden.mean(dim=1)
                chunk_weights = torch.full((len(subset),), hidden.shape[1], dtype=torch.float32)
            value = value.float().cpu()
            for row, (sample_index, _) in enumerate(subset):
                output[sample_index] += value[row] * chunk_weights[row]
                total_weights[sample_index] += chunk_weights[row]
        valid = total_weights > 0
        output[valid] /= total_weights[valid, None]
        return output

    def decode_video(self, video_path: str) -> list[torch.Tensor]:
        selected: list[torch.Tensor] = []
        try:
            with av.open(video_path) as container:
                if not container.streams.video:
                    return selected
                stream = container.streams.video[0]
                duration = None
                if container.duration:
                    duration = float(container.duration / av.time_base)
                elif stream.duration and stream.time_base:
                    duration = float(stream.duration * stream.time_base)
                if duration and duration > 0:
                    targets = np.linspace(0.0, duration, self.num_video_frames, endpoint=False)
                    targets += duration / (2 * self.num_video_frames)
                    target_index = 0
                    for frame in container.decode(video=0):
                        timestamp = float(frame.time or 0.0)
                        if target_index < len(targets) and timestamp >= targets[target_index]:
                            image = Image.fromarray(frame.to_ndarray(format="rgb24"))
                            selected.append(self.visual_transform(image))
                            target_index += 1
                        if target_index >= len(targets):
                            break
                else:
                    for frame_index, frame in enumerate(container.decode(video=0)):
                        if frame_index % 12 == 0 and len(selected) < self.num_video_frames:
                            image = Image.fromarray(frame.to_ndarray(format="rgb24"))
                            selected.append(self.visual_transform(image))
        except Exception:
            return []
        return selected

    @torch.inference_mode()
    def encode_video(self, frames: list[torch.Tensor]) -> torch.Tensor:
        return self.encode_video_batch([frames])[0]

    @torch.inference_mode()
    def encode_video_batch(self, frame_lists: list[list[torch.Tensor]]) -> torch.Tensor:
        output = torch.zeros(len(frame_lists), 512, dtype=torch.float32)
        counts = torch.zeros(len(frame_lists), dtype=torch.float32)
        flat: list[tuple[int, torch.Tensor]] = [
            (sample_index, frame)
            for sample_index, frames in enumerate(frame_lists)
            for frame in frames
        ]
        for start in range(0, len(flat), self.visual_batch_size):
            subset = flat[start : start + self.visual_batch_size]
            batch = torch.stack([frame for _, frame in subset]).to(self.device)
            with _autocast(self.device):
                features = self.visual_model(batch)
            features = features.float().cpu()
            indices = torch.tensor([sample_index for sample_index, _ in subset], dtype=torch.long)
            output.index_add_(0, indices, features)
            counts.index_add_(0, indices, torch.ones(len(subset)))
        valid = counts > 0
        output[valid] /= counts[valid, None]
        return output

    def extract_records(self, records) -> dict:
        text = self.encode_text([record.text for record in records])
        audio_features = torch.zeros(len(records), 768, dtype=torch.float32)
        visual_features = torch.zeros(len(records), 512, dtype=torch.float32)
        masks = torch.zeros(len(records), 3, dtype=torch.bool)
        masks[:, 0] = True
        errors = []
        for start in range(0, len(records), self.media_batch_size):
            subset = records[start : start + self.media_batch_size]
            waveforms = [self.decode_audio(record.video_path) if record.has_audio else None for record in subset]
            frame_lists = [self.decode_video(record.video_path) if record.has_video else [] for record in subset]
            audio_features[start : start + len(subset)] = self.encode_audio_batch(waveforms)
            visual_features[start : start + len(subset)] = self.encode_video_batch(frame_lists)
            for row, (record, waveform, frames) in enumerate(zip(subset, waveforms, frame_lists), start=start):
                has_audio = waveform is not None and waveform.numel() > 0
                has_video = bool(frames)
                masks[row, 1] = has_audio
                masks[row, 2] = has_video
                if record.has_audio and not has_audio:
                    errors.append({"sample_id": record.sample_id, "modality": "audio", "path": record.video_path})
                if record.has_video and not has_video:
                    errors.append({"sample_id": record.sample_id, "modality": "video", "path": record.video_path})
        return {
            "sample_ids": [record.sample_id for record in records],
            "text_features": text,
            "audio_features": audio_features,
            "visual_features": visual_features,
            "modality_mask": masks,
            "errors": errors,
            "signature": self.signature,
        }


def finalize_split_index(config: dict, extractor: MeldFeatureExtractor, split: str, records) -> dict | None:
    output_dir = Path(config["dataset"]["feature_root"]) / split
    shard_size = int(config["features"]["shard_size"])
    index = {"split": split, "signature": extractor.signature, "shards": [], "warnings": []}
    for shard_index, start in enumerate(range(0, len(records), shard_size)):
        path = output_dir / f"shard-{shard_index:05d}.pt"
        if not path.exists():
            return None
        subset = records[start : start + shard_size]
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("signature") != extractor.signature or payload.get("sample_ids") != [r.sample_id for r in subset]:
            return None
        index["shards"].append({"path": str(path), "count": len(subset), "errors": payload.get("errors", [])})
    index["total"] = len(records)
    write_json(output_dir / "index.json", index)
    return index


def extract_split(
    config: dict,
    extractor: MeldFeatureExtractor,
    split: str,
    force: bool = False,
    partition_index: int = 0,
    num_partitions: int = 1,
    min_shard: int = 0,
    max_shard: int | None = None,
) -> dict:
    if not 0 <= partition_index < num_partitions:
        raise ValueError("partition_index must be in [0, num_partitions)")
    records, warnings = build_meld_manifest(config, split)
    output_dir = Path(config["dataset"]["feature_root"]) / split
    output_dir.mkdir(parents=True, exist_ok=True)
    shard_size = int(config["features"]["shard_size"])
    index = {
        "split": split,
        "signature": extractor.signature,
        "partition_index": partition_index,
        "num_partitions": num_partitions,
        "shards": [],
        "warnings": warnings,
    }
    for shard_index, start in enumerate(range(0, len(records), shard_size)):
        if shard_index < min_shard or (max_shard is not None and shard_index > max_shard):
            continue
        if shard_index % num_partitions != partition_index:
            continue
        path = output_dir / f"shard-{shard_index:05d}.pt"
        subset = records[start : start + shard_size]
        if path.exists() and not force:
            cached = torch.load(path, map_location="cpu", weights_only=False)
            if cached.get("signature") == extractor.signature and cached.get("sample_ids") == [r.sample_id for r in subset]:
                index["shards"].append({"path": str(path), "count": len(subset), "errors": cached.get("errors", [])})
                continue
        payload = extractor.extract_records(subset)
        temporary = path.with_suffix(".tmp")
        torch.save(payload, temporary)
        temporary.replace(path)
        index["shards"].append({"path": str(path), "count": len(subset), "errors": payload["errors"]})
        write_json(output_dir / f"index-part-{partition_index}-of-{num_partitions}.json", index)
        print(f"[{split}] wrote {path.name}: {start + len(subset)}/{len(records)}")
    index["processed"] = sum(item["count"] for item in index["shards"])
    write_json(output_dir / f"index-part-{partition_index}-of-{num_partitions}.json", index)
    complete = finalize_split_index(config, extractor, split, records)
    return complete or index


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/meld.yaml")
    parser.add_argument("--splits", nargs="+", choices=("train", "valid", "test"), default=("train", "valid", "test"))
    parser.add_argument("--device")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--partition-index", type=int, default=0)
    parser.add_argument("--num-partitions", type=int, default=1)
    parser.add_argument("--min-shard", type=int, default=0)
    parser.add_argument("--max-shard", type=int)
    args = parser.parse_args()
    config = load_config(args.config)
    extractor = MeldFeatureExtractor(config, args.device)
    reports = {
        split: extract_split(
            config,
            extractor,
            split,
            args.force,
            args.partition_index,
            args.num_partitions,
            args.min_shard,
            args.max_shard,
        )
        for split in args.splits
    }
    print(json.dumps({split: report.get("total", report.get("processed", 0)) for split, report in reports.items()}, indent=2))


if __name__ == "__main__":
    main()
