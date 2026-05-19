'Core module for persona-aware text emotion recognition.'

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import lightning as L
import torch
from torchmetrics.classification import MulticlassAccuracy, MulticlassConfusionMatrix, MulticlassF1Score

from config import P2MConfig, add_config_arguments, config_from_args
from dataloader import P2MDataModule
from train import P2MLightningModule, build_datamodule_and_cache, flatten_valid


def select_device(config: P2MConfig) -> torch.device:
    'English documentation.'
    if config.accelerator == "cpu":
        return torch.device("cpu")
    if config.accelerator in {"gpu", "cuda", "auto"} and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@torch.no_grad()
def evaluate_checkpoint(checkpoint: str, split: str, args: argparse.Namespace) -> Dict:
    'English documentation.'
    config = config_from_args(args)
    datamodule, cache = build_datamodule_and_cache(config)
    model = P2MLightningModule.load_from_checkpoint(
        checkpoint,
        config=config,
        tokenizer_len=len(datamodule.tokenizer),
        num_speakers=datamodule.num_speakers,
        persona_cache=cache,
    )
    model.eval()
    device = select_device(config)
    model.to(device)
    loader = datamodule.val_dataloader() if split == "valid" else datamodule.test_dataloader()

    f1_weighted = MulticlassF1Score(num_classes=config.num_emotions, average="weighted").to(device)
    f1_pc = MulticlassF1Score(num_classes=config.num_emotions, average=None).to(device)
    acc = MulticlassAccuracy(num_classes=config.num_emotions, average="weighted").to(device)
    confusion = MulticlassConfusionMatrix(num_classes=config.num_emotions).to(device)

    for i, batch in enumerate(loader):
        if args.fast_dev and i >= 1:
            break
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        output = model(batch, return_aux=False)
        logits_v, labels_v = flatten_valid(output.emotion_logits, batch["emotions"], batch["mask"])
        preds = torch.argmax(logits_v, dim=-1)
        f1_weighted(preds, labels_v)
        f1_pc(preds, labels_v)
        acc(preds, labels_v)
        confusion(preds, labels_v)

    result = {
        "checkpoint": checkpoint,
        "dataset": config.dataset_name,
        "split": split,
        "weighted_f1": float(f1_weighted.compute().detach().cpu()),
        "accuracy": float(acc.compute().detach().cpu()),
        "per_class_f1": {
            label: float(value)
            for label, value in zip(config.emotion_labels, f1_pc.compute().detach().cpu().tolist())
        },
        "confusion_matrix": confusion.compute().detach().cpu().int().tolist(),
    }
    return result


def parse_args() -> argparse.Namespace:
    'English documentation.'
    parser = argparse.ArgumentParser(description='English documentation.')
    parser.add_argument("--checkpoint", type=str, required=True, help='English documentation.')
    parser.add_argument("--split", type=str, default="test", choices=["valid", "test"], help='English documentation.')
    parser.add_argument("--output_json", type=str, default="", help='English documentation.')
    parser.add_argument("--fast_dev", action="store_true", help='English documentation.')
    add_config_arguments(parser)
    return parser.parse_args()


def main() -> None:
    'English documentation.'
    args = parse_args()
    result = evaluate_checkpoint(args.checkpoint, args.split, args)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.output_json:
        path = Path(args.output_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
