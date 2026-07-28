from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from torchmetrics.classification import MulticlassAccuracy, MulticlassF1Score

from p2m.data.datamodule import P2MDataModule
from p2m.lightning import P2MLightningModule


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--split", choices=("valid", "test"), default="valid")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output")
    parser.add_argument("--text-model-path")
    parser.add_argument("--checkpoint")
    parser.add_argument(
        "--disabled-modalities", nargs="+", choices=("text", "audio", "visual")
    )
    parser.add_argument("--pseudo-persona", action="store_true")
    parser.add_argument("--pseudo-persona-blend", type=float, default=0.5)
    parser.add_argument("--pseudo-persona-temperature", type=float, default=1.0)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    config = json.loads((run_dir / "resolved_run_config.json").read_text(encoding="utf-8"))
    if args.text_model_path:
        config.setdefault("advanced", {})["text_model_path"] = args.text_model_path
    if args.disabled_modalities is not None:
        config["dataset"]["disabled_modalities"] = args.disabled_modalities
    result = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    variant = result.get("model_variant", result["variant"])
    data_module = P2MDataModule(config, variant)
    data_module.setup("fit")
    module = P2MLightningModule(
        data_module.data_info, config, variant, int(result["seed"]), str(run_dir)
    )
    checkpoint_path = args.checkpoint or result["best_checkpoint"]
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    incompatible = module.load_state_dict(checkpoint["state_dict"], strict=False)
    allowed = {"model.emotion_log_priors"}
    unexpected = set(incompatible.unexpected_keys) - allowed
    missing = set(incompatible.missing_keys) - allowed
    if unexpected or missing:
        raise RuntimeError(
            f"Checkpoint mismatch; missing={sorted(missing)}, unexpected={sorted(unexpected)}"
        )
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    module.to(device).eval()
    loader = data_module.val_dataloader() if args.split == "valid" else data_module.test_dataloader()
    def actor_from_sample_id(sample_id: str) -> str:
        utterance_id = sample_id.split(":", 1)[-1]
        local_speaker = utterance_id.rsplit("_", 1)[-1][:1]
        if not utterance_id.startswith("Ses") or local_speaker not in ("F", "M"):
            raise ValueError("Pseudo-Persona currently supports IEMOCAP sample IDs")
        return f"{utterance_id[:5]}{local_speaker}"

    def predict(persona_by_actor: dict[str, torch.Tensor] | None = None):
        records = []
        labels = []
        predictions = []
        with torch.inference_mode():
            for batch in loader:
                sample_ids = batch.pop("sample_id")
                if persona_by_actor is not None:
                    batch["persona_emotion_distribution"] = torch.stack(
                        [persona_by_actor[actor_from_sample_id(value)] for value in sample_ids]
                    )
                batch = {key: value.to(device) for key, value in batch.items()}
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.bfloat16,
                    enabled=device.type == "cuda",
                ):
                    logits = module(batch).emotion_logits
                probabilities = logits.softmax(dim=-1).float().cpu()
                target = batch["emotion_labels"].cpu()
                predicted = probabilities.argmax(dim=-1)
                labels.append(target)
                predictions.append(predicted)
                for sample_id, label, prediction, probability in zip(
                    sample_ids, target, predicted, probabilities
                ):
                    records.append(
                        {
                            "sample_id": sample_id,
                            "target": int(label),
                            "prediction": int(prediction),
                            "probabilities": probability.tolist(),
                        }
                    )
        return records, torch.cat(labels), torch.cat(predictions)

    records, labels_tensor, predictions_tensor = predict()
    pseudo_persona = None
    if args.pseudo_persona:
        if not 0.0 <= args.pseudo_persona_blend <= 1.0:
            raise ValueError("--pseudo-persona-blend must be in [0, 1]")
        if args.pseudo_persona_temperature <= 0.0:
            raise ValueError("--pseudo-persona-temperature must be positive")
        grouped: dict[str, list[torch.Tensor]] = defaultdict(list)
        for record in records:
            grouped[actor_from_sample_id(record["sample_id"])].append(
                torch.tensor(record["probabilities"], dtype=torch.float32)
            )
        global_distribution = data_module.data_info.emotion_counts.float()
        global_distribution /= global_distribution.sum()
        pseudo_persona = {}
        for actor, probabilities in grouped.items():
            distribution = torch.stack(probabilities).mean(dim=0)
            distribution = distribution.pow(1.0 / args.pseudo_persona_temperature)
            distribution /= distribution.sum()
            distribution = (
                args.pseudo_persona_blend * distribution
                + (1.0 - args.pseudo_persona_blend) * global_distribution
            )
            pseudo_persona[actor] = distribution
        records, labels_tensor, predictions_tensor = predict(pseudo_persona)
        for record in records:
            record["pseudo_persona_actor"] = actor_from_sample_id(record["sample_id"])
            record["pseudo_persona_distribution"] = pseudo_persona[
                record["pseudo_persona_actor"]
            ].tolist()
    num_classes = data_module.data_info.num_emotions
    metrics = {
        "acc": float(MulticlassAccuracy(num_classes=num_classes, average="micro")(predictions_tensor, labels_tensor)),
        "weighted_f1": float(
            MulticlassF1Score(num_classes=num_classes, average="weighted")(predictions_tensor, labels_tensor)
        ),
        "macro_f1": float(
            MulticlassF1Score(num_classes=num_classes, average="macro")(predictions_tensor, labels_tensor)
        ),
        "per_class_f1": MulticlassF1Score(num_classes=num_classes, average=None)(
            predictions_tensor, labels_tensor
        ).tolist(),
    }
    output = Path(args.output) if args.output else run_dir / f"{args.split}-predictions.jsonl"
    with output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    metrics_path = output.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({"checkpoint": checkpoint_path, "output": str(output), **metrics}, indent=2))


if __name__ == "__main__":
    main()
