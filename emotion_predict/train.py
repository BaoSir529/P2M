'Core module for persona-aware text emotion recognition.'

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Optional, Tuple

import lightning as L
import torch
import torch.nn as nn
import torch.optim as optim
from lightning.pytorch import seed_everything
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint, RichProgressBar
from lightning.pytorch.loggers import TensorBoardLogger
from torchmetrics import MetricCollection
from torchmetrics.classification import MulticlassAccuracy, MulticlassF1Score, MulticlassPrecision, MulticlassRecall
from transformers import get_linear_schedule_with_warmup

from path_utils import ensure_project_root_on_path

ensure_project_root_on_path()

from config import P2MConfig, add_config_arguments, config_from_args
from dataloader import P2MDataModule
from model import EmotionPredictorOutput, RobertaEmotionPredictor


def flatten_valid(logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    'English documentation.'
    num_classes = logits.size(-1)
    logits_flat = logits.reshape(-1, num_classes)
    labels_flat = labels.reshape(-1)
    mask_flat = mask.reshape(-1)
    valid = mask_flat & (labels_flat >= 0)
    return logits_flat[valid], labels_flat[valid]


class EmotionPredictLightningModule(L.LightningModule):
    'English documentation.'

    def __init__(
        self,
        config: P2MConfig,
        tokenizer_len: int,
        persona_module_path: str = "",
        enable_persona_connector: bool = False,
        freeze_persona_connector: bool = True,
        emotion_class_weights: Optional[torch.Tensor] = None,
    ) -> None:
        'English documentation.'
        super().__init__()
        self.save_hyperparameters(ignore=["config"])
        self.config = config
        self.model = RobertaEmotionPredictor(
            config=config,
            tokenizer_len=tokenizer_len,
            persona_module_path=persona_module_path,
            enable_persona_connector=enable_persona_connector,
            freeze_persona_connector=freeze_persona_connector,
        )
        weight = emotion_class_weights
        if weight is None and config.emotion_class_weights:
            weight = torch.tensor(config.emotion_class_weights, dtype=torch.float32)
        if weight is not None:
            self.register_buffer("emotion_weight", weight.detach().float())
            weight = self.emotion_weight
        self.loss_fn = nn.CrossEntropyLoss(weight=weight, ignore_index=-1, label_smoothing=config.label_smoothing)

        metrics = MetricCollection(
            {
                "p": MulticlassPrecision(num_classes=config.num_emotions, average="weighted"),
                "r": MulticlassRecall(num_classes=config.num_emotions, average="weighted"),
                "f1": MulticlassF1Score(num_classes=config.num_emotions, average="weighted"),
                "acc": MulticlassAccuracy(num_classes=config.num_emotions, average="weighted"),
            }
        )
        pc_metrics = MetricCollection({"f1_pc": MulticlassF1Score(num_classes=config.num_emotions, average=None)})
        self.train_metrics = metrics.clone(prefix="train_emotion_")
        self.val_metrics = metrics.clone(prefix="val_emotion_")
        self.test_metrics = metrics.clone(prefix="test_emotion_")
        self.val_pc_metrics = pc_metrics.clone(prefix="val_emotion_")
        self.test_pc_metrics = pc_metrics.clone(prefix="test_emotion_")

    def forward(self, batch: Dict) -> EmotionPredictorOutput:
        'English documentation.'
        return self.model(
            batch["roberta_token"],
            batch["roberta_masks"],
            batch["roberta_clause"],
            batch["speaker_ids"],
            batch["mask"],
        )

    def _loss_and_preds(self, batch: Dict) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        'English documentation.'
        output = self(batch)
        logits_v, labels_v = flatten_valid(output.emotion_logits, batch["emotions"], batch["mask"])
        loss = self.loss_fn(logits_v, labels_v)
        preds = torch.argmax(logits_v, dim=-1)
        return loss, preds, labels_v

    def training_step(self, batch: Dict, batch_idx: int) -> torch.Tensor:
        'English documentation.'
        loss, preds, labels = self._loss_and_preds(batch)
        self.train_metrics(preds, labels)
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log_dict(self.train_metrics, on_step=False, on_epoch=True, prog_bar=False)
        return loss

    def validation_step(self, batch: Dict, batch_idx: int) -> None:
        'English documentation.'
        loss, preds, labels = self._loss_and_preds(batch)
        self.val_metrics(preds, labels)
        self.val_pc_metrics(preds, labels)
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=False)

    def on_validation_epoch_end(self) -> None:
        'English documentation.'
        results = self.val_metrics.compute()
        pc = self.val_pc_metrics.compute()
        self.log_dict(results, prog_bar=True)
        if "val_emotion_f1_pc" in pc:
            for idx, label in enumerate(self.config.emotion_labels):
                self.log(f"val_f1_{label}", pc["val_emotion_f1_pc"][idx], prog_bar=False)
        self.val_metrics.reset()
        self.val_pc_metrics.reset()

    def test_step(self, batch: Dict, batch_idx: int) -> None:
        'English documentation.'
        _, preds, labels = self._loss_and_preds(batch)
        self.test_metrics(preds, labels)
        self.test_pc_metrics(preds, labels)

    def on_test_epoch_end(self) -> None:
        'English documentation.'
        results = self.test_metrics.compute()
        pc = self.test_pc_metrics.compute()
        self.log_dict(results, prog_bar=False)
        if "test_emotion_f1_pc" in pc:
            for idx, label in enumerate(self.config.emotion_labels):
                self.log(f"test_f1_{label}", pc["test_emotion_f1_pc"][idx])
        self.test_metrics.reset()
        self.test_pc_metrics.reset()

    def configure_optimizers(self):
        'English documentation.'
        no_decay = ["bias", "LayerNorm.weight"]

        def groups(named_params, lr: float, wd: float):
            'English documentation.'
            params = [(name, param) for name, param in named_params if param.requires_grad]
            decay = [p for n, p in params if not any(nd in n for nd in no_decay)]
            nodecay = [p for n, p in params if any(nd in n for nd in no_decay)]
            out = []
            if decay:
                out.append({"params": decay, "lr": lr, "weight_decay": wd})
            if nodecay:
                out.append({"params": nodecay, "lr": lr, "weight_decay": 0.0})
            return out

        param_groups = []
        param_groups += groups(self.model.roberta.named_parameters(), self.config.lr_roberta, self.config.weight_decay)
        param_groups += groups(self.model.classifier.named_parameters(), self.config.lr, self.config.weight_decay)
        if self.model.persona_connector is not None:
            param_groups += groups(self.model.persona_connector.named_parameters(), self.config.lr_persona, self.config.weight_decay)
        optimizer = optim.AdamW(param_groups, eps=self.config.adam_epsilon)
        total_steps = max(1, self.trainer.estimated_stepping_batches)
        warmup_steps = int(self.config.warmup_ratio * total_steps)
        scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}


def build_config(args: argparse.Namespace) -> P2MConfig:
    'English documentation.'
    if args.output_dir is None:
        args.output_dir = str(Path(__file__).resolve().parent / "outputs")
    if args.experiment_name is None:
        args.experiment_name = "emotion_baseline"
    return config_from_args(args)


def build_datamodule(config: P2MConfig) -> P2MDataModule:
    'English documentation.'
    dm = P2MDataModule(config)
    dm.setup("fit")
    return dm


def build_emotion_class_weights(config: P2MConfig, dm: P2MDataModule) -> Optional[torch.Tensor]:
    'English documentation.'
    if config.emotion_class_weights:
        return torch.tensor(config.emotion_class_weights, dtype=torch.float32)
    if config.class_weight_power <= 0:
        return None
    counts = torch.zeros(config.num_emotions, dtype=torch.float32)
    for item in dm.train_set.examples:
        labels = item.emotions[item.emotions >= 0]
        counts += torch.bincount(labels, minlength=config.num_emotions).float()
    inv = counts.clamp_min(1.0).pow(-config.class_weight_power)
    return inv / inv.mean().clamp_min(1e-8)


def build_trainer(config: P2MConfig) -> L.Trainer:
    'English documentation.'
    out_dir = Path(config.output_dir)
    logger = TensorBoardLogger(save_dir=str(out_dir / "logs"), name=config.experiment_name)
    ckpt = ModelCheckpoint(
        dirpath=str(out_dir / "checkpoints" / config.experiment_name),
        monitor="val_emotion_f1",
        mode="max",
        save_top_k=1,
        filename="best-{epoch}-{val_emotion_f1:.4f}",
    )
    early = EarlyStopping(monitor="val_emotion_f1", mode="max", patience=config.early_stop_patience)
    trainer_kwargs = {
        "logger": logger,
        "max_epochs": config.epochs,
        "accelerator": config.accelerator,
        "devices": config.devices,
        "precision": config.precision,
        "accumulate_grad_batches": config.gradient_accumulation_steps,
        "gradient_clip_val": config.max_grad_norm,
        "log_every_n_steps": config.log_every_n_steps,
        "callbacks": [RichProgressBar(), ckpt, early],
        "fast_dev_run": config.fast_dev_run,
    }
    if config.limit_train_batches is not None:
        trainer_kwargs["limit_train_batches"] = config.limit_train_batches
    if config.limit_val_batches is not None:
        trainer_kwargs["limit_val_batches"] = config.limit_val_batches
    if config.limit_test_batches is not None:
        trainer_kwargs["limit_test_batches"] = config.limit_test_batches
    return L.Trainer(**trainer_kwargs)


def run_fit(args: argparse.Namespace) -> None:
    'English documentation.'
    config = build_config(args)
    seed_everything(config.seed, workers=True)
    dm = build_datamodule(config)
    emotion_class_weights = build_emotion_class_weights(config, dm)
    model = EmotionPredictLightningModule(
        config=config,
        tokenizer_len=len(dm.tokenizer),
        persona_module_path=args.persona_module_path,
        enable_persona_connector=args.enable_persona_connector,
        freeze_persona_connector=args.freeze_persona_connector,
        emotion_class_weights=emotion_class_weights,
    )
    config.save_json(Path(config.output_dir) / "configs" / f"{config.experiment_name}.json")
    trainer = build_trainer(config)
    trainer.fit(model, datamodule=dm)


def run_test(args: argparse.Namespace) -> None:
    'English documentation.'
    config = build_config(args)
    seed_everything(config.seed, workers=True)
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
    trainer = build_trainer(config)
    trainer.test(model, datamodule=dm)


def parse_args() -> argparse.Namespace:
    'English documentation.'
    parser = argparse.ArgumentParser(description='English documentation.')
    parser.add_argument("--mode", type=str, default="fit", choices=["fit", "test"], help='English documentation.')
    parser.add_argument("--checkpoint", type=str, default="", help='English documentation.')
    parser.add_argument("--enable_persona_connector", action="store_true", help='English documentation.')
    parser.add_argument("--persona_module_path", type=str, default="", help='English documentation.')
    parser.add_argument("--freeze_persona_connector", action="store_true", default=True, help='English documentation.')
    add_config_arguments(parser)
    return parser.parse_args()


def main() -> None:
    'English documentation.'
    args = parse_args()
    if args.mode == "fit":
        run_fit(args)
    else:
        if not args.checkpoint:
            raise ValueError('English documentation.')
        run_test(args)


if __name__ == "__main__":
    main()
