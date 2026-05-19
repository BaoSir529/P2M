'Core module for persona-aware text emotion recognition.'

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import torch
from torchmetrics.classification import (
    MulticlassAccuracy,
    MulticlassConfusionMatrix,
    MulticlassF1Score,
    MulticlassPrecision,
    MulticlassRecall,
)

from path_utils import ensure_project_root_on_path

ensure_project_root_on_path()

from config import P2MConfig, add_config_arguments, config_from_args
from train import EmotionPredictLightningModule, build_datamodule, flatten_valid


def select_device(config: P2MConfig) -> torch.device:
    'English documentation.'
    if config.accelerator == "cpu":
        return torch.device("cpu")
    if config.accelerator in {"gpu", "cuda", "auto"} and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_config(args: argparse.Namespace) -> P2MConfig:
    'English documentation.'
    if args.output_dir is None:
        args.output_dir = str(Path(__file__).resolve().parent / "outputs")
    return config_from_args(args)


@torch.no_grad()
def evaluate(args: argparse.Namespace) -> Dict:
    'English documentation.'
    config = build_config(args)
    dm = build_datamodule(config)
    model = EmotionPredictLightningModule.load_from_checkpoint(
        args.checkpoint,
        config=config,
        tokenizer_len=len(dm.tokenizer),
        persona_module_path=args.persona_module_path,
        enable_persona_connector=args.enable_persona_connector,
        freeze_persona_connector=args.freeze_persona_connector,
        strict=False,
    )
    model.eval()
    device = select_device(config)
    model.to(device)
    loader = dm.val_dataloader() if args.split == "valid" else dm.test_dataloader()

    wf1 = MulticlassF1Score(num_classes=config.num_emotions, average="weighted").to(device)
    precision = MulticlassPrecision(num_classes=config.num_emotions, average="weighted").to(device)
    recall = MulticlassRecall(num_classes=config.num_emotions, average="weighted").to(device)
    f1_pc = MulticlassF1Score(num_classes=config.num_emotions, average=None).to(device)
    acc = MulticlassAccuracy(num_classes=config.num_emotions, average="weighted").to(device)
    confusion = MulticlassConfusionMatrix(num_classes=config.num_emotions).to(device)

    for batch_idx, batch in enumerate(loader):
        if args.fast_dev and batch_idx >= 1:
            break
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        output = model(batch)
        logits_v, labels_v = flatten_valid(output.emotion_logits, batch["emotions"], batch["mask"])
        preds = torch.argmax(logits_v, dim=-1)
        wf1(preds, labels_v)
        precision(preds, labels_v)
        recall(preds, labels_v)
        f1_pc(preds, labels_v)
        acc(preds, labels_v)
        confusion(preds, labels_v)

    return {
        "checkpoint": args.checkpoint,
        "persona_module_path": args.persona_module_path if args.enable_persona_connector else "",
        "persona_enabled": bool(args.enable_persona_connector),
        "split": args.split,
        "weighted_precision": float(precision.compute().detach().cpu()),
        "weighted_recall": float(recall.compute().detach().cpu()),
        "weighted_f1": float(wf1.compute().detach().cpu()),
        "accuracy": float(acc.compute().detach().cpu()),
        "per_class_f1": {
            label: float(value)
            for label, value in zip(config.emotion_labels, f1_pc.compute().detach().cpu().tolist())
        },
        "confusion_matrix": confusion.compute().detach().cpu().int().tolist(),
    }


def parse_args() -> argparse.Namespace:
    'English documentation.'
    parser = argparse.ArgumentParser(description='English documentation.')
    parser.add_argument("--checkpoint", type=str, required=True, help='English documentation.')
    parser.add_argument("--split", type=str, default="test", choices=["valid", "test"], help='English documentation.')
    parser.add_argument("--output_json", type=str, default="", help='English documentation.')
    parser.add_argument("--fast_dev", action="store_true", help='English documentation.')
    parser.add_argument("--enable_persona_connector", action="store_true", help='English documentation.')
    parser.add_argument("--persona_module_path", type=str, default="", help='English documentation.')
    parser.add_argument("--freeze_persona_connector", action="store_true", default=True, help='English documentation.')
    add_config_arguments(parser)
    return parser.parse_args()


def main() -> None:
    'English documentation.'
    args = parse_args()
    result = evaluate(args)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.output_json:
        path = Path(args.output_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
