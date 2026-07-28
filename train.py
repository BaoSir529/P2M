from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger

from p2m.config import load_config
from p2m.data.datamodule import P2MDataModule
from p2m.lightning import P2MLightningModule


def git_revision() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def resolved_run_metadata(config: dict, data_module: P2MDataModule, devices: int) -> dict:
    info = data_module.data_info
    training = config["training"]
    dataset = config["dataset"]
    feature_version = "iemocap-legacy-pkl"
    if dataset["name"] == "meld":
        index_path = Path(dataset["feature_root"]) / "train/index.json"
        if index_path.is_file():
            signature = json.loads(index_path.read_text(encoding="utf-8")).get("signature", {})
            feature_version = signature.get("model_hashes", signature)
    return {
        "git_commit": git_revision(),
        "feature_version": feature_version,
        "effective_global_batch_size": int(training["batch_size"])
        * int(training["accumulate_grad_batches"])
        * devices,
        "split_sizes": {
            "train": len(data_module.train_dataset),
            "valid": len(data_module.valid_dataset),
            "test": len(data_module.test_dataset),
        },
        "label_mapping": {
            "emotion": dataset.get("emotion_labels"),
            "sentiment": dataset.get("sentiment_labels", ["neutral", "positive", "negative"]),
        },
        "speaker_vocabulary": info.speaker_names,
        "persona_statistics": info.persona_distributions.tolist(),
        "persona_valid_mask": info.persona_valid_mask.tolist(),
        "persona_prior_source": info.persona_prior_source,
        "external_persona_priors": (
            info.external_persona_priors.tolist()
            if info.external_persona_priors is not None
            else None
        ),
    }


def json_safe(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().item() if value.numel() == 1 else value.detach().cpu().tolist()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--variant", choices=("full", "no_persona", "enhanced", "advanced"), default="full")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-label", help="artifact/W&B label; model variant remains --variant")
    parser.add_argument("--sampler-power", type=float)
    parser.add_argument("--class-weight-power", type=float)
    parser.add_argument("--class-weight-cap", type=float)
    parser.add_argument("--focal-gamma", type=float)
    parser.add_argument("--label-smoothing", type=float)
    parser.add_argument("--logit-adjustment-tau", type=float)
    parser.add_argument("--supcon-temperature", type=float)
    parser.add_argument("--context-window", type=int)
    parser.add_argument("--context-layers", type=int)
    parser.add_argument(
        "--context-encoder-type", choices=("transformer", "bilstm")
    )
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--encoder-learning-rate", type=float)
    parser.add_argument("--text-model-path")
    parser.add_argument("--pretrained-emotion-head", action="store_true")
    parser.add_argument("--pretrained-emotion-scale", type=float)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--accumulate-grad-batches", type=int)
    parser.add_argument("--text-context-window", type=int)
    parser.add_argument("--text-context-order", choices=("chronological", "distance"))
    parser.add_argument("--text-speaker-style", choices=("actual", "relative"))
    parser.add_argument("--max-text-length", type=int)
    parser.add_argument("--extend-position-embeddings", type=int)
    parser.add_argument("--freeze-encoder-layers", type=int)
    parser.add_argument("--dynamic-persona-scale", type=float)
    parser.add_argument("--disable-persona", action="store_true")
    parser.add_argument("--speaker-relation", action="store_true")
    parser.add_argument("--audio-logit-prior", action="store_true")
    parser.add_argument("--late-modality-fusion", action="store_true")
    parser.add_argument("--sentiment-conditioning", action="store_true")
    parser.add_argument("--domain-adversarial", action="store_true")
    parser.add_argument("--domain-reversal-scale", type=float)
    parser.add_argument("--pair-discrimination", action="store_true")
    parser.add_argument("--pair-logit-scale", type=float)
    parser.add_argument("--text-pooling", choices=("cls", "mean", "target_mean", "hybrid"))
    parser.add_argument("--speaker-loss-weight", type=float)
    parser.add_argument("--sentiment-loss-weight", type=float)
    parser.add_argument("--cons-loss-weight", type=float)
    parser.add_argument("--supcon-loss-weight", type=float)
    parser.add_argument("--soft-f1-loss-weight", type=float)
    parser.add_argument("--domain-loss-weight", type=float)
    parser.add_argument("--pair-loss-weight", type=float)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--skip-test", action="store_true")
    parser.add_argument("--save-last", action="store_true")
    parser.add_argument("--test-checkpoint")
    parser.add_argument("--feature-root")
    parser.add_argument("--persona-prior-file")
    parser.add_argument(
        "--persona-mask-speakers",
        nargs="+",
        help=(
            "Training speakers whose Persona prior is replaced by the shared Other "
            "fallback while their utterances remain in the supervised data."
        ),
    )
    parser.add_argument("--audio-feature-dim", type=int)
    parser.add_argument("--iemocap-validation-session", type=int)
    parser.add_argument("--iemocap-validation-ratio", type=float)
    parser.add_argument(
        "--feature-normalization", choices=("none", "global", "session", "conversation")
    )
    parser.add_argument(
        "--disabled-modalities", nargs="+", choices=("text", "audio", "visual")
    )
    parser.add_argument(
        "--test-disabled-modalities", nargs="+", choices=("text", "audio", "visual")
    )
    parser.add_argument("--devices", type=int)
    parser.add_argument("--strategy")
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--limit-train-batches", type=int)
    parser.add_argument("--limit-val-batches", type=int)
    parser.add_argument("--limit-test-batches", type=int)
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.feature_root:
        config["dataset"]["feature_root"] = args.feature_root
    if args.persona_prior_file:
        config["dataset"]["persona_prior_path"] = str(
            Path(args.persona_prior_file).expanduser().resolve()
        )
    if args.persona_mask_speakers is not None:
        config["dataset"]["persona_mask_speakers"] = args.persona_mask_speakers
    if args.audio_feature_dim is not None:
        dimensions = list(config["dataset"]["feature_dims"])
        dimensions[1] = args.audio_feature_dim
        config["dataset"]["feature_dims"] = dimensions
    if args.iemocap_validation_session is not None:
        config["dataset"]["validation_session"] = args.iemocap_validation_session
    if args.iemocap_validation_ratio is not None:
        if not 0.0 < args.iemocap_validation_ratio < 1.0:
            raise ValueError("--iemocap-validation-ratio must be between 0 and 1")
        config["dataset"].pop("validation_session", None)
        config["dataset"]["validation_ratio"] = args.iemocap_validation_ratio
    if args.feature_normalization is not None:
        config["dataset"]["feature_normalization"] = args.feature_normalization
    if args.disabled_modalities is not None:
        config["dataset"]["disabled_modalities"] = args.disabled_modalities
    if args.test_disabled_modalities is not None:
        config.setdefault(
            "advanced" if args.variant == "advanced" else "enhanced", {}
        )["test_disabled_modalities"] = args.test_disabled_modalities
    for argument in (
        "sampler_power",
        "class_weight_power",
        "class_weight_cap",
        "focal_gamma",
        "label_smoothing",
        "logit_adjustment_tau",
        "supcon_temperature",
        "context_window",
        "context_layers",
        "context_encoder_type",
    ):
        value = getattr(args, argument)
        if value is not None:
            config.setdefault(
                "advanced" if args.variant == "advanced" else "enhanced", {}
            )[argument] = value
    for argument in (
        "encoder_learning_rate",
        "text_model_path",
        "text_context_window",
        "text_context_order",
        "text_speaker_style",
        "max_text_length",
        "extend_position_embeddings",
        "freeze_encoder_layers",
        "dynamic_persona_scale",
        "text_pooling",
        "domain_reversal_scale",
        "pair_logit_scale",
        "pretrained_emotion_scale",
    ):
        value = getattr(args, argument)
        if value is not None:
            config.setdefault("advanced", {})[argument] = value
    if args.speaker_relation:
        config.setdefault("advanced", {})["speaker_relation"] = True
    if args.pretrained_emotion_head:
        config.setdefault("advanced", {})["pretrained_emotion_head"] = True
    if args.audio_logit_prior:
        config.setdefault("advanced", {})["audio_logit_prior"] = True
    if args.late_modality_fusion:
        config.setdefault("advanced", {})["late_modality_fusion"] = True
    if args.sentiment_conditioning:
        config.setdefault("advanced", {})["sentiment_conditioning"] = True
    if args.domain_adversarial:
        config.setdefault("advanced", {})["domain_adversarial"] = True
    if args.pair_discrimination:
        config.setdefault("advanced", {})["pair_discrimination"] = True
    if args.disable_persona:
        config.setdefault("advanced", {})["disable_persona"] = True
    for argument, key in (
        ("speaker_loss_weight", "speaker"),
        ("sentiment_loss_weight", "sentiment"),
        ("cons_loss_weight", "cons"),
        ("supcon_loss_weight", "supcon"),
        ("soft_f1_loss_weight", "soft_f1"),
        ("domain_loss_weight", "domain"),
        ("pair_loss_weight", "pair"),
    ):
        value = getattr(args, argument)
        if value is not None:
            config.setdefault("advanced", {}).setdefault("loss_weights", {})[key] = value
    dataset_name = config["dataset"]["name"]
    training = config["training"]
    if args.variant in ("enhanced", "advanced"):
        training.update(config.get(args.variant, {}).get("training", {}))
    if args.learning_rate is not None:
        training["learning_rate"] = args.learning_rate
    if args.batch_size is not None:
        training["batch_size"] = args.batch_size
    if args.accumulate_grad_batches is not None:
        training["accumulate_grad_batches"] = args.accumulate_grad_batches
    if args.patience is not None:
        training["patience"] = args.patience
    pl.seed_everything(args.seed, workers=True)
    torch.set_float32_matmul_precision("high")
    data_module = P2MDataModule(config, args.variant)
    data_module.setup("fit")
    run_label = args.run_label or args.variant
    output_dir = Path(training["output_root"]) / dataset_name / run_label / f"seed{args.seed}"
    checkpoint_dir = Path(training["checkpoint_root"]) / dataset_name / run_label / f"seed{args.seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    devices = args.devices if args.devices is not None else int(training.get("devices", 1))
    run_metadata = resolved_run_metadata(config, data_module, devices)
    resolved_config = {
        **{key: value for key, value in config.items() if not key.startswith("_")},
        "run": {
            "dataset": dataset_name,
            "variant": args.variant,
            "run_label": run_label,
            "seed": args.seed,
            **run_metadata,
        },
    }
    (output_dir / "resolved_run_config.json").write_text(
        json.dumps(resolved_config, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    logger = False
    if not args.no_wandb:
        wandb_cfg = config["wandb"]
        logger = WandbLogger(
            entity=wandb_cfg["entity"],
            project=wandb_cfg["project"],
            name=f"{dataset_name}-{run_label}-seed{args.seed}",
            group=f"{dataset_name}/{run_label}",
            tags=[
                dataset_name,
                args.variant,
                run_label,
                f"seed-{args.seed}",
                f"feature-{run_metadata['feature_version'] if isinstance(run_metadata['feature_version'], str) else 'meld-v1'}",
                f"git-{run_metadata['git_commit']}",
            ],
            save_dir=str(output_dir),
            log_model=wandb_cfg.get("log_model", False),
            mode=wandb_cfg.get("mode", "online"),
            config=resolved_config,
        )

    module = P2MLightningModule(data_module.data_info, config, args.variant, args.seed, str(output_dir))
    monitor = training.get("monitor", "val/loss")
    monitor_mode = training.get("monitor_mode", "min")
    checkpoint = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename="epoch{epoch:03d}-step{step}",
        monitor=monitor,
        mode=monitor_mode,
        save_top_k=1,
        save_last=args.save_last,
        auto_insert_metric_name=False,
    )
    callbacks = [
        checkpoint,
        EarlyStopping(monitor=monitor, mode=monitor_mode, patience=int(training["patience"])),
    ]
    if logger:
        callbacks.append(LearningRateMonitor(logging_interval="step"))
    strategy = args.strategy or training.get("strategy", "auto")
    if devices > 1 and strategy == "auto":
        strategy = "ddp"
    trainer_kwargs = {
        "accelerator": "gpu" if torch.cuda.is_available() else "cpu",
        "devices": devices if torch.cuda.is_available() else 1,
        "strategy": strategy,
        "precision": training["precision"] if torch.cuda.is_available() else "32-true",
        "max_epochs": args.max_epochs or int(training["max_epochs"]),
        "accumulate_grad_batches": int(training["accumulate_grad_batches"]),
        "gradient_clip_val": float(training["gradient_clip_val"]),
        "callbacks": callbacks,
        "logger": logger,
        "deterministic": True,
        "default_root_dir": str(output_dir),
        "log_every_n_steps": 1,
        "enable_progress_bar": bool(training.get("enable_progress_bar", True)),
    }
    for argument in ("limit_train_batches", "limit_val_batches", "limit_test_batches"):
        value = getattr(args, argument.replace("limit_", "limit_").replace("_batches", "_batches"), None)
        if value is not None:
            trainer_kwargs[argument] = value
    trainer = pl.Trainer(**trainer_kwargs)
    if args.test_checkpoint:
        test_results = trainer.test(
            module, datamodule=data_module, ckpt_path=args.test_checkpoint
        )
    else:
        trainer.fit(module, datamodule=data_module)
        test_results = (
            []
            if args.skip_test
            else trainer.test(module, datamodule=data_module, ckpt_path="best")
        )
    result = {
        "dataset": dataset_name,
        "variant": run_label,
        "model_variant": args.variant,
        "seed": args.seed,
        "best_checkpoint": checkpoint.best_model_path,
        "monitor": monitor,
        "best_monitor_score": json_safe(checkpoint.best_model_score),
        "best_val_loss": (
            json_safe(checkpoint.best_model_score) if monitor == "val/loss" else None
        ),
        "test": {key: json_safe(value) for key, value in (test_results[0] if test_results else {}).items()},
    }
    if trainer.is_global_zero:
        with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2)
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
