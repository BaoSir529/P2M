from __future__ import annotations

import json
from pathlib import Path

import pytorch_lightning as pl
import torch
from torch.optim.lr_scheduler import LambdaLR
from torchmetrics.classification import MulticlassAccuracy, MulticlassF1Score

from p2m.data.datamodule import DataInfo
from p2m.models import P2MModel


class P2MLightningModule(pl.LightningModule):
    def __init__(self, data_info: DataInfo, config: dict, variant: str, seed: int, prediction_dir: str):
        super().__init__()
        self.config = config
        self.variant = variant
        self.seed = seed
        self.prediction_dir = Path(prediction_dir)
        model_config = {
            **config["model"],
            "enhanced": config.get("enhanced", {}),
            "advanced": config.get("advanced", {}),
        }
        self.model = P2MModel(data_info, model_config, variant)
        self.loss_weights = {
            **config["model"]["loss_weights"],
            **(config.get("advanced", {}).get("loss_weights", {}) if variant == "advanced" else {}),
        }
        self.loss_weights.setdefault("supcon", 0.0)
        self.loss_weights.setdefault("soft_f1", 0.0)
        self.loss_weights.setdefault("domain", 0.0)
        self.loss_weights.setdefault("pair", 0.0)
        self.training_config = config["training"]
        self.save_hyperparameters(
            {
                "dataset": data_info.dataset_name,
                "variant": variant,
                "seed": seed,
                "feature_dims": data_info.feature_dims,
                "num_speakers": data_info.num_speakers,
                "model": config["model"],
                "training": config["training"],
            }
        )
        self.stage_metrics = torch.nn.ModuleDict(
            {
                f"{stage}_metrics": torch.nn.ModuleDict(
                    {
                        "acc": MulticlassAccuracy(num_classes=data_info.num_emotions, average="micro"),
                        "weighted_f1": MulticlassF1Score(num_classes=data_info.num_emotions, average="weighted"),
                        "macro_f1": MulticlassF1Score(num_classes=data_info.num_emotions, average="macro"),
                    }
                )
                for stage in ("train", "val", "test")
            }
        )
        self.test_class_f1 = MulticlassF1Score(num_classes=data_info.num_emotions, average=None)
        self._test_predictions: list[dict] = []

    def forward(self, batch: dict):
        return self.model(batch)

    def _shared_step(self, batch: dict, stage: str):
        output = self.model(batch)
        total, losses = self.model.compute_loss(output, batch, self.loss_weights)
        batch_size = batch["emotion_labels"].shape[0]
        self.log(
            f"{stage}/loss",
            total,
            on_step=stage == "train",
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
            batch_size=batch_size,
        )
        for name, value in losses.items():
            self.log(
                f"{stage}/loss_{name}",
                value,
                on_step=False,
                on_epoch=True,
                sync_dist=True,
                batch_size=batch_size,
            )
        predictions = output.emotion_logits.argmax(dim=-1)
        metrics = self.stage_metrics[f"{stage}_metrics"]
        metrics["acc"].update(predictions, batch["emotion_labels"])
        metrics["weighted_f1"].update(predictions, batch["emotion_labels"])
        metrics["macro_f1"].update(predictions, batch["emotion_labels"])
        self.log(f"{stage}/acc", metrics["acc"], on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log(
            f"{stage}/weighted_f1",
            metrics["weighted_f1"],
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )
        self.log(
            f"{stage}/macro_f1",
            metrics["macro_f1"],
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            sync_dist=True,
        )
        if stage == "test":
            self.test_class_f1.update(predictions, batch["emotion_labels"])
            probabilities = output.emotion_logits.softmax(dim=-1).detach().float().cpu()
            for index, sample_id in enumerate(batch["sample_id"]):
                self._test_predictions.append(
                    {
                        "sample_id": sample_id,
                        "target": int(batch["emotion_labels"][index].detach().cpu()),
                        "prediction": int(predictions[index].detach().cpu()),
                        "probabilities": probabilities[index].tolist(),
                    }
                )
        return total

    def training_step(self, batch: dict, batch_idx: int):
        return self._shared_step(batch, "train")

    def on_train_epoch_start(self) -> None:
        if self.variant == "advanced":
            self.model.text_encoder.train()
            if self.model.use_pretrained_emotion_head:
                self.model.pretrained_emotion_classifier.train()

    def validation_step(self, batch: dict, batch_idx: int):
        self._shared_step(batch, "val")

    def test_step(self, batch: dict, batch_idx: int):
        self._shared_step(batch, "test")

    def on_test_epoch_end(self) -> None:
        per_class = self.test_class_f1.compute()
        for index, value in enumerate(per_class):
            self.log(f"test/f1_class_{index}", value, sync_dist=True)
        self.test_class_f1.reset()
        self.prediction_dir.mkdir(parents=True, exist_ok=True)
        output_path = self.prediction_dir / f"predictions-rank{self.global_rank}.jsonl"
        with output_path.open("w", encoding="utf-8") as handle:
            for record in self._test_predictions:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._test_predictions.clear()

    def configure_optimizers(self):
        learning_rate = float(self.training_config["learning_rate"])
        if self.variant == "advanced":
            encoder_parameters = {
                id(parameter)
                for parameter in self.model.text_encoder.parameters()
                if parameter.requires_grad
            }
            if self.model.use_pretrained_emotion_head:
                encoder_parameters.update(
                    id(parameter)
                    for parameter in self.model.pretrained_emotion_classifier.parameters()
                    if parameter.requires_grad
                )
            parameter_groups = [
                {
                    "params": [
                        parameter
                        for parameter in self.parameters()
                        if parameter.requires_grad and id(parameter) not in encoder_parameters
                    ],
                    "lr": learning_rate,
                },
                {
                    "params": [
                        parameter
                        for parameter in self.parameters()
                        if parameter.requires_grad and id(parameter) in encoder_parameters
                    ],
                    "lr": float(self.config["advanced"].get("encoder_learning_rate", 1e-5)),
                },
            ]
        else:
            parameter_groups = [parameter for parameter in self.parameters() if parameter.requires_grad]
        optimizer = torch.optim.AdamW(
            parameter_groups,
            lr=learning_rate,
            weight_decay=float(self.training_config["weight_decay"]),
        )
        total_steps = max(1, int(self.trainer.estimated_stepping_batches))
        warmup_steps = int(total_steps * float(self.training_config["warmup_ratio"]))

        def schedule(step: int) -> float:
            if warmup_steps and step < warmup_steps:
                return max(step, 1) / warmup_steps
            remaining = total_steps - step
            decay_steps = max(1, total_steps - warmup_steps)
            return max(0.0, remaining / decay_steps)

        scheduler = LambdaLR(optimizer, schedule)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step", "frequency": 1},
        }
