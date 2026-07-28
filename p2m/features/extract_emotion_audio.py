from __future__ import annotations

import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import av
import numpy as np
import torch
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

from p2m.config import load_config
from p2m.data.common import write_json
from p2m.data.meld import build_meld_manifest


def decode_audio(path: str, sample_rate: int) -> torch.Tensor | None:
    chunks = []
    try:
        with av.open(path) as container:
            if not container.streams.audio:
                return None
            resampler = av.AudioResampler(format="fltp", layout="mono", rate=sample_rate)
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


class EmotionAudioEncoder:
    def __init__(self, model_path: str, device: str, batch_size: int = 16):
        self.device = torch.device(device)
        self.processor = AutoFeatureExtractor.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModelForAudioClassification.from_pretrained(
            model_path, local_files_only=True
        ).eval().to(self.device)
        self.sample_rate = int(self.processor.sampling_rate)
        self.batch_size = batch_size
        self.max_samples = 30 * self.sample_rate

    @torch.inference_mode()
    def __call__(self, waveforms: list[torch.Tensor | None]) -> torch.Tensor:
        feature_dim = int(self.model.config.classifier_proj_size) + int(self.model.config.num_labels)
        output = torch.zeros(len(waveforms), feature_dim)
        weights = torch.zeros(len(waveforms))
        chunks = [
            (sample_index, chunk)
            for sample_index, waveform in enumerate(waveforms)
            if waveform is not None and waveform.numel()
            for chunk in waveform.split(self.max_samples)
        ]
        for start in range(0, len(chunks), self.batch_size):
            subset = chunks[start : start + self.batch_size]
            inputs = self.processor(
                [chunk.numpy() for _, chunk in subset],
                sampling_rate=self.sample_rate,
                padding=True,
                return_attention_mask=True,
                return_tensors="pt",
            )
            input_values = inputs["input_values"].to(self.device)
            attention_mask = inputs["attention_mask"].to(self.device)
            autocast = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if self.device.type == "cuda"
                else nullcontext()
            )
            with autocast:
                hidden = self.model.wav2vec2(
                    input_values=input_values, attention_mask=attention_mask
                ).last_hidden_state
                feature_mask = self.model._get_feature_vector_attention_mask(
                    hidden.shape[1], attention_mask
                )
                denominator = feature_mask.sum(dim=1, keepdim=True).clamp_min(1)
                pooled = (hidden * feature_mask.unsqueeze(-1)).sum(dim=1) / denominator
                projected = self.model.projector(pooled)
                logits = self.model.classifier(projected)
                encoded = torch.cat([projected, logits], dim=-1)
            encoded = encoded.float().cpu()
            chunk_weights = denominator[:, 0].float().cpu()
            for row, (sample_index, _) in enumerate(subset):
                output[sample_index] += encoded[row] * chunk_weights[row]
                weights[sample_index] += chunk_weights[row]
        valid = weights > 0
        output[valid] /= weights[valid, None]
        return output


def finalize(config: dict, output_root: Path, splits: list[str]) -> None:
    base_root = Path(config["dataset"]["feature_root"])
    for split in splits:
        base_index = json.loads((base_root / split / "index.json").read_text(encoding="utf-8"))
        shards = []
        for shard_index, base_shard in enumerate(base_index["shards"]):
            path = output_root / split / f"shard-{shard_index:05d}.pt"
            if not path.is_file():
                raise FileNotFoundError(path)
            payload = torch.load(path, map_location="cpu", weights_only=False)
            shards.append({"path": str(path), "count": len(payload["sample_ids"]), "errors": payload.get("errors", [])})
        write_json(
            output_root / split / "index.json",
            {
                "split": split,
                "total": sum(item["count"] for item in shards),
                "signature": {"audio": "wav2vec-crema-emotion-projected-plus-logits-v1"},
                "shards": shards,
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/meld.yaml")
    parser.add_argument(
        "--model-path",
        default="models/wav2vec-base-emotion",
    )
    parser.add_argument(
        "--output-root",
        default="artifacts/features/meld_emotion_audio",
    )
    parser.add_argument("--splits", nargs="+", default=("train", "valid", "test"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--partition-index", type=int, default=0)
    parser.add_argument("--num-partitions", type=int, default=1)
    parser.add_argument("--finalize-only", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    output_root = Path(args.output_root)
    if args.finalize_only:
        finalize(config, output_root, list(args.splits))
        return
    encoder = EmotionAudioEncoder(args.model_path, args.device, args.batch_size)
    base_root = Path(config["dataset"]["feature_root"])
    for split in args.splits:
        records, _ = build_meld_manifest(config, split)
        base_index = json.loads((base_root / split / "index.json").read_text(encoding="utf-8"))
        offset = 0
        for shard_index, base_shard in enumerate(base_index["shards"]):
            count = int(base_shard["count"])
            subset = records[offset : offset + count]
            offset += count
            if shard_index % args.num_partitions != args.partition_index:
                continue
            output_dir = output_root / split
            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = output_dir / f"shard-{shard_index:05d}.pt"
            if output_path.is_file():
                continue
            base_payload = torch.load(base_shard["path"], map_location="cpu", weights_only=False)
            waveforms = [decode_audio(record.video_path, encoder.sample_rate) for record in subset]
            audio_features = encoder(waveforms)
            modality_mask = base_payload["modality_mask"].clone()
            for row, waveform in enumerate(waveforms):
                modality_mask[row, 1] = waveform is not None and waveform.numel() > 0
            payload = {
                **base_payload,
                "audio_features": audio_features,
                "modality_mask": modality_mask,
                "signature": {"audio": "wav2vec-crema-emotion-projected-plus-logits-v1"},
            }
            temporary = output_path.with_suffix(".tmp")
            torch.save(payload, temporary)
            temporary.replace(output_path)
            print(f"[{args.partition_index}/{args.num_partitions}] {split} {shard_index + 1}/{len(base_index['shards'])}", flush=True)


if __name__ == "__main__":
    main()
