'Core module for persona-aware text emotion recognition.'

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import lightning as L
import torch
import torch.nn as nn
import torch.optim as optim
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint, RichProgressBar
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch import seed_everything
from torchmetrics import MetricCollection
from torchmetrics.classification import MulticlassAccuracy, MulticlassF1Score, MulticlassPrecision, MulticlassRecall
from transformers import get_linear_schedule_with_warmup

from config import P2MConfig, add_config_arguments, config_from_args
from dataloader import P2MDataModule
from emotion_classify import P2MModelOutput, TextBackboneWithP2M
from persona_modules import PersonaRegularizationLoss, zero_scalar
from persona_prior import PersonaPriorBuilder, PersonaPriorCache


def flatten_valid(logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    'English documentation.'
    num_classes = logits.size(-1)
    logits_flat = logits.reshape(-1, num_classes)
    labels_flat = labels.reshape(-1)
    mask_flat = mask.reshape(-1)
    valid = mask_flat & (labels_flat >= 0)
    return logits_flat[valid], labels_flat[valid]


class P2MLightningModule(L.LightningModule):
    'English documentation.'

    def __init__(
        self,
        config: P2MConfig,
        tokenizer_len: int,
        num_speakers: int,
        persona_cache: PersonaPriorCache,
    ) -> None:
        'English documentation.'
        super().__init__()
        self.save_hyperparameters(ignore=["config", "persona_cache"])
        self.config = config
        self.model = TextBackboneWithP2M(config, tokenizer_len, num_speakers, persona_cache)
        self.loss_emotion = self._build_ce_loss(config.emotion_class_weights)
        self.loss_sentiment = self._build_ce_loss(config.sentiment_class_weights)
        self.loss_speaker = nn.CrossEntropyLoss(ignore_index=-1)

        emotion_metrics = MetricCollection(
            {
                "p": MulticlassPrecision(num_classes=config.num_emotions, average="weighted"),
                "r": MulticlassRecall(num_classes=config.num_emotions, average="weighted"),
                "f1": MulticlassF1Score(num_classes=config.num_emotions, average="weighted"),
                "acc": MulticlassAccuracy(num_classes=config.num_emotions, average="weighted"),
            }
        )
        per_class_f1 = MetricCollection(
            {"f1_pc": MulticlassF1Score(num_classes=config.num_emotions, average=None)}
        )
        self.train_emotion_metrics = emotion_metrics.clone(prefix="train_emotion_")
        self.val_emotion_metrics = emotion_metrics.clone(prefix="val_emotion_")
        self.test_emotion_metrics = emotion_metrics.clone(prefix="test_emotion_")
        self.val_emotion_f1_pc = per_class_f1.clone(prefix="val_emotion_")
        self.test_emotion_f1_pc = per_class_f1.clone(prefix="test_emotion_")

    def _build_ce_loss(self, weights: list[float]) -> nn.CrossEntropyLoss:
        'English documentation.'
        weight_tensor = torch.tensor(weights, dtype=torch.float32) if weights else None
        if weight_tensor is not None:
            self.register_buffer(f"ce_weight_{len(self._buffers)}", weight_tensor)
            weight_tensor = list(self._buffers.values())[-1]
        return nn.CrossEntropyLoss(weight=weight_tensor, ignore_index=-1)

    def forward(self, batch: Dict, return_aux: bool = True) -> P2MModelOutput:
        'English documentation.'
        return self.model(
            batch["roberta_token"],
            batch["roberta_masks"],
            batch["roberta_clause"],
            batch["speaker_ids"],
            return_aux=return_aux,
        )

    def _task_losses(self, output: P2MModelOutput, batch: Dict) -> Dict[str, torch.Tensor]:
        'English documentation.'
        mask = batch["mask"]
        emo_logits, emo_labels = flatten_valid(output.emotion_logits, batch["emotions"], mask)
        loss_e = self.loss_emotion(emo_logits, emo_labels)

        if output.sentiment_logits is None:
            loss_s = zero_scalar(output.emotion_logits)
        else:
            sent_logits, sent_labels = flatten_valid(output.sentiment_logits, batch["sentiments"], mask)
            loss_s = self.loss_sentiment(sent_logits, sent_labels)

        if output.speaker_logits is None:
            loss_p = zero_scalar(output.emotion_logits)
        else:
            speaker_logits, speaker_labels = flatten_valid(output.speaker_logits, batch["speaker_ids"], mask)
            loss_p = self.loss_speaker(speaker_logits, speaker_labels)

        loss_task = self.config.lambda_e * loss_e + self.config.lambda_s * loss_s + self.config.lambda_p * loss_p
        return {"L_e": loss_e, "L_s": loss_s, "L_p": loss_p, "L_task": loss_task}

    def _regularization_losses(self, output: P2MModelOutput, batch: Dict) -> Dict[str, torch.Tensor]:
        'English documentation.'
        ref = output.emotion_logits
        if not self.config.enable_persona_modulation:
            zero = zero_scalar(ref)
            return {"L_struct": zero, "L_dist": zero, "L_cons": zero, "L_KL": zero}

        loss_struct = PersonaRegularizationLoss.prior_structure_alignment(
            output.all_persona_z,
            output.all_persona_prior,
            output.delta_m,
            output.valid_speaker_mask,
            delta_m_l2=self.config.delta_m_l2,
        )
        loss_dist = PersonaRegularizationLoss.speaker_distinctness(
            output.all_persona_z,
            output.valid_speaker_mask,
            delta=self.config.distinct_delta,
        )
        loss_cons = PersonaRegularizationLoss.utterance_consistency(
            output.fused_features,
            batch["speaker_ids"],
            batch["mask"],
        )
        loss_kl = PersonaRegularizationLoss.kl_divergence(
            output.pve_mu,
            output.pve_logvar,
            output.valid_speaker_mask,
            reference=ref,
        )
        return {"L_struct": loss_struct, "L_dist": loss_dist, "L_cons": loss_cons, "L_KL": loss_kl}

    def _total_loss(self, task_losses: Dict[str, torch.Tensor], reg_losses: Dict[str, torch.Tensor]) -> torch.Tensor:
        'English documentation.'
        return (
            task_losses["L_task"]
            + self.config.lambda_struct * reg_losses["L_struct"]
            + self.config.lambda_dist * reg_losses["L_dist"]
            + self.config.lambda_cons * reg_losses["L_cons"]
            + self.config.lambda_kl * reg_losses["L_KL"]
        )

    def training_step(self, batch: Dict, batch_idx: int) -> torch.Tensor:
        'English documentation.'
        output = self(batch, return_aux=True)
        task_losses = self._task_losses(output, batch)
        reg_losses = self._regularization_losses(output, batch)
        total = self._total_loss(task_losses, reg_losses)

        logits_v, labels_v = flatten_valid(output.emotion_logits, batch["emotions"], batch["mask"])
        preds = torch.argmax(logits_v, dim=-1)
        self.train_emotion_metrics(preds, labels_v)

        self.log_dict({f"train_{k}": v for k, v in task_losses.items()}, on_step=True, on_epoch=True, prog_bar=False)
        self.log_dict({f"train_{k}": v for k, v in reg_losses.items()}, on_step=True, on_epoch=True, prog_bar=False)
        self.log("train_total_loss", total, on_step=True, on_epoch=True, prog_bar=True)
        self.log_dict(self.train_emotion_metrics, on_step=False, on_epoch=True, prog_bar=False)
        return total

    def validation_step(self, batch: Dict, batch_idx: int) -> None:
        'English documentation.'
        output = self(batch, return_aux=True)
        task_losses = self._task_losses(output, batch)
        logits_v, labels_v = flatten_valid(output.emotion_logits, batch["emotions"], batch["mask"])
        preds = torch.argmax(logits_v, dim=-1)
        self.val_emotion_metrics(preds, labels_v)
        self.val_emotion_f1_pc(preds, labels_v)
        self.log_dict({f"val_{k}": v for k, v in task_losses.items()}, on_step=False, on_epoch=True, prog_bar=False)

    def on_validation_epoch_end(self) -> None:
        'English documentation.'
        results = self.val_emotion_metrics.compute()
        pc = self.val_emotion_f1_pc.compute()
        self.log_dict(results, prog_bar=True)
        if "val_emotion_f1_pc" in pc:
            for idx, label in enumerate(self.config.emotion_labels):
                self.log(f"val_f1_{label}", pc["val_emotion_f1_pc"][idx], prog_bar=False)
        self.val_emotion_metrics.reset()
        self.val_emotion_f1_pc.reset()

    def test_step(self, batch: Dict, batch_idx: int) -> None:
        'English documentation.'
        output = self(batch, return_aux=True)
        logits_v, labels_v = flatten_valid(output.emotion_logits, batch["emotions"], batch["mask"])
        preds = torch.argmax(logits_v, dim=-1)
        self.test_emotion_metrics(preds, labels_v)
        self.test_emotion_f1_pc(preds, labels_v)

    def on_test_epoch_end(self) -> None:
        'English documentation.'
        results = self.test_emotion_metrics.compute()
        pc = self.test_emotion_f1_pc.compute()
        self.log_dict(results, prog_bar=False)
        if "test_emotion_f1_pc" in pc:
            for idx, label in enumerate(self.config.emotion_labels):
                self.log(f"test_f1_{label}", pc["test_emotion_f1_pc"][idx])
        self.test_emotion_metrics.reset()
        self.test_emotion_f1_pc.reset()

    def configure_optimizers(self):
        'English documentation.'
        no_decay = ["bias", "LayerNorm.weight"]

        def group_params(named_params, lr: float, wd: float):
            'English documentation.'
            params = [(name, param) for name, param in named_params if param.requires_grad]
            decay = [p for n, p in params if not any(nd in n for nd in no_decay)]
            nodecay = [p for n, p in params if any(nd in n for nd in no_decay)]
            groups = []
            if decay:
                groups.append({"params": decay, "lr": lr, "weight_decay": wd})
            if nodecay:
                groups.append({"params": nodecay, "lr": lr, "weight_decay": 0.0})
            return groups

        groups = []
        groups += group_params(self.model.roberta.named_parameters(), self.config.lr_roberta, self.config.weight_decay)
        persona_modules = [self.model.persona_mapping]
        if self.model.pve is not None:
            persona_modules.append(self.model.pve)
        if self.model.film is not None:
            persona_modules.append(self.model.film)
        if self.model.concat_fusion is not None:
            persona_modules.append(self.model.concat_fusion)
        for module in persona_modules:
            groups += group_params(module.named_parameters(), self.config.lr_persona, self.config.weight_decay)
        groups += group_params(self.model.emotion_classifier.named_parameters(), self.config.lr, self.config.weight_decay)
        groups += group_params(self.model.sentiment_classifier.named_parameters(), self.config.lr, self.config.weight_decay)
        groups += group_params(self.model.speaker_classifier.named_parameters(), self.config.lr, self.config.weight_decay)

        optimizer = optim.AdamW(groups, eps=self.config.adam_epsilon)
        total_steps = max(1, self.trainer.estimated_stepping_batches)
        warmup_steps = int(self.config.warmup_ratio * total_steps)
        scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}


class PersonaExportCallback(L.Callback):
    'English documentation.'

    def __init__(self, output_dir: str) -> None:
        'English documentation.'
        super().__init__()
        self.output_dir = Path(output_dir)

    def on_fit_end(self, trainer: L.Trainer, pl_module: P2MLightningModule) -> None:
        'English documentation.'
        if trainer.global_rank != 0:
            return
        self.output_dir.mkdir(parents=True, exist_ok=True)
        path = self.output_dir / "persona_module.pt"
        torch.save(pl_module.model.export_persona_state(), path)


def build_datamodule_and_cache(config: P2MConfig, force_rebuild_prior: bool = False) -> Tuple[P2MDataModule, PersonaPriorCache]:
    'English documentation.'
    datamodule = P2MDataModule(config)
    datamodule.setup("fit")
    cache = PersonaPriorBuilder(config).build(datamodule.speaker2id, force_rebuild=force_rebuild_prior)
    return datamodule, cache


def build_trainer(config: P2MConfig) -> L.Trainer:
    'English documentation.'
    out_dir = Path(config.output_dir)
    logger = TensorBoardLogger(save_dir=str(out_dir / "logs"), name=config.experiment_name)
    ckpt = ModelCheckpoint(
        dirpath=str(out_dir / "checkpoints" / config.experiment_name),
        monitor=config.monitor_metric,
        mode="max",
        save_top_k=1,
        filename="best-{epoch}-{val_emotion_f1:.4f}",
    )
    early = EarlyStopping(
        monitor=config.monitor_metric,
        patience=config.early_stop_patience,
        mode="max",
        min_delta=1e-4,
        verbose=True,
    )
    callbacks = [RichProgressBar(), ckpt, early, PersonaExportCallback(str(out_dir / "persona_exports" / config.experiment_name))]
    trainer_kwargs = {
        "logger": logger,
        "max_epochs": config.epochs,
        "accelerator": config.accelerator,
        "devices": config.devices,
        "precision": config.precision,
        "accumulate_grad_batches": config.gradient_accumulation_steps,
        "gradient_clip_val": config.max_grad_norm,
        "log_every_n_steps": config.log_every_n_steps,
        "callbacks": callbacks,
        "fast_dev_run": config.fast_dev_run,
    }
    if config.limit_train_batches is not None:
        trainer_kwargs["limit_train_batches"] = config.limit_train_batches
    if config.limit_val_batches is not None:
        trainer_kwargs["limit_val_batches"] = config.limit_val_batches
    if config.limit_test_batches is not None:
        trainer_kwargs["limit_test_batches"] = config.limit_test_batches
    return L.Trainer(**trainer_kwargs)


def run_fit(config: P2MConfig, force_rebuild_prior: bool = False) -> None:
    'English documentation.'
    seed_everything(config.seed, workers=True)
    datamodule, cache = build_datamodule_and_cache(config, force_rebuild_prior=force_rebuild_prior)
    model = P2MLightningModule(config, len(datamodule.tokenizer), datamodule.num_speakers, cache)
    config_path = Path(config.output_dir) / "configs" / f"{config.experiment_name}.json"
    config.save_json(config_path)
    trainer = build_trainer(config)
    trainer.fit(model, datamodule=datamodule)


def run_test(config: P2MConfig, checkpoint: str, force_rebuild_prior: bool = False) -> None:
    'English documentation.'
    seed_everything(config.seed, workers=True)
    datamodule, cache = build_datamodule_and_cache(config, force_rebuild_prior=force_rebuild_prior)
    model = P2MLightningModule.load_from_checkpoint(
        checkpoint,
        config=config,
        tokenizer_len=len(datamodule.tokenizer),
        num_speakers=datamodule.num_speakers,
        persona_cache=cache,
    )
    trainer = build_trainer(config)
    trainer.test(model, datamodule=datamodule)


def parse_args() -> argparse.Namespace:
    'English documentation.'
    parser = argparse.ArgumentParser(description='English documentation.')
    parser.add_argument("--mode", type=str, default="fit", choices=["fit", "test"], help='English documentation.')
    parser.add_argument("--checkpoint", type=str, default="", help='English documentation.')
    parser.add_argument("--force_rebuild_prior", action="store_true", help='English documentation.')
    add_config_arguments(parser)
    return parser.parse_args()


def main() -> None:
    'English documentation.'
    args = parse_args()
    config = config_from_args(args)
    if args.mode == "fit":
        run_fit(config, force_rebuild_prior=args.force_rebuild_prior)
    else:
        if not args.checkpoint:
            raise ValueError('English documentation.')
        run_test(config, checkpoint=args.checkpoint, force_rebuild_prior=args.force_rebuild_prior)


if __name__ == "__main__":
    main()
