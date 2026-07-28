from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from p2m.data.datamodule import P2MDataModule
from p2m.data.persona import load_persona_prior_file
from p2m.data.persona_questionnaire import PERSONA_ROSTER
from p2m.lightning import P2MLightningModule
from p2m.tools.evaluate_persona_construction import compatible_state_dict
from p2m.tools.unseen_speaker_persona import (
    classification_metrics,
    load_run,
    summarize_paired_deltas,
    summarize_seed_metrics,
)


CONDITIONS = ("other", "train_history", "human_b5")
MAIN_SPEAKERS = tuple(PERSONA_ROSTER["meld"])


def predict(
    module: P2MLightningModule,
    loader,
    metadata_by_id: dict[str, dict],
    heldout_speaker: str,
    train_distribution: torch.Tensor,
    human_prior: torch.Tensor,
    condition: str,
    device: torch.device,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    sample_ids_all = []
    labels_all = []
    probabilities_all = []
    with torch.inference_mode():
        for batch in loader:
            sample_ids = batch.pop("sample_id")
            speakers = [metadata_by_id[value]["speaker"] for value in sample_ids]
            override_mask = torch.tensor(
                [speaker == heldout_speaker for speaker in speakers], dtype=torch.bool
            )
            if condition == "train_history":
                batch["persona_emotion_distribution"] = train_distribution.expand(
                    len(sample_ids), -1
                ).clone()
                batch["persona_override_mask"] = override_mask
            elif condition == "human_b5":
                batch["persona_prior_override"] = human_prior.expand(
                    len(sample_ids), -1
                ).clone()
                batch["persona_override_mask"] = override_mask
            elif condition != "other":
                raise ValueError(f"Unknown condition: {condition}")
            batch = {key: value.to(device) for key, value in batch.items()}
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                logits = module(batch).emotion_logits
            sample_ids_all.extend(sample_ids)
            labels_all.append(batch["emotion_labels"].detach().cpu())
            probabilities_all.append(logits.softmax(dim=-1).float().cpu())
    return (
        sample_ids_all,
        torch.cat(labels_all).numpy(),
        torch.cat(probabilities_all).numpy(),
    )


def composite_probabilities(
    probabilities_by_speaker: dict[str, np.ndarray],
    sample_speakers: np.ndarray,
    main_speakers: tuple[str, ...],
) -> np.ndarray:
    """Build one unique full-test prediction from six Persona-holdout models.

    Main-character rows come from that character's own holdout model.  Rows for
    all remaining speakers are the probability mean across the six models.
    Thus every test utterance occurs exactly once in the resulting matrix.
    """

    missing = set(main_speakers) - set(probabilities_by_speaker)
    if missing:
        raise ValueError(f"Missing holdout probabilities for {sorted(missing)}")
    arrays = [probabilities_by_speaker[speaker] for speaker in main_speakers]
    if len({array.shape for array in arrays}) != 1:
        raise ValueError("Holdout probability arrays must have identical shapes")
    composite = np.stack(arrays).mean(axis=0)
    for speaker in main_speakers:
        mask = sample_speakers == speaker
        composite[mask] = probabilities_by_speaker[speaker][mask]
    return composite


def render_markdown(payload: dict) -> str:
    main_count = payload["combined"]["num_main_character_utterances"]
    full_count = payload["combined"]["num_full_test_utterances"]
    lines = [
        "# MELD 主角 Persona 掩盖实验",
        "",
        "## 设置",
        "",
        "依次掩盖 Chandler、Joey、Monica、Phoebe、Rachel、Ross 的 Persona：训练话语和监督信号保留，但被掩盖角色训练时只使用共享 Other。测试时仅替换该角色的 Persona，比较 Other、仅由训练标签统计的 History，以及冻结的三人 Mini-IPIP 问卷均值 Human B5。",
        "",
        f"模型为相同配置的 {payload['model_variant']} P2M，每个角色使用 5 个种子（13/21/42/87/100）。这是 Persona-unseen，而非身份或训练数据完全未见；`train_history` 不读取验证/测试标签。合并主角子集共 {main_count} 条，每条话语仅统计一次。",
        "",
        "## 各角色目标子集 W-F1（5 seeds 均值±样本标准差，%）",
        "",
        "| 掩盖角色 | 测试话语数 | Other | Train History | Human B5 | Human−Other |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for speaker in payload["speakers"]:
        record = payload["per_speaker"][speaker]
        values = record["seed_summary"]["target_utterances"]
        cells = [
            f"{100 * values[condition]['weighted_f1']['mean']:.2f}±"
            f"{100 * values[condition]['weighted_f1']['std']:.2f}"
            for condition in CONDITIONS
        ]
        delta = record["paired_deltas_vs_other"]["human_b5"]["weighted_f1"][
            "mean"
        ]
        lines.append(
            f"| {speaker} | {record['num_target_utterances']} | "
            + " | ".join(cells)
            + f" | {100 * delta:+.2f} |"
        )
    lines.extend(["", "## 合并结果（5 seeds 均值±样本标准差，%）", ""])
    for scope, title in (
        ("main_characters", f"主角去重子集（{main_count} 条）"),
        ("full_test", f"完整 MELD 测试集（{full_count} 条）"),
    ):
        lines.extend(
            [
                f"### {title}",
                "",
                "| 条件 | Acc. | W-P | W-R | W-F1 | Macro-F1 | ΔW-F1 vs Other |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for condition in CONDITIONS:
            summary = payload["combined"]["seed_summary"][scope][condition]
            delta = (
                0.0
                if condition == "other"
                else payload["combined"]["paired_deltas_vs_other"][scope][condition][
                    "weighted_f1"
                ]["mean"]
            )
            lines.append(
                f"| {condition} | "
                f"{100 * summary['accuracy']['mean']:.2f}±{100 * summary['accuracy']['std']:.2f} | "
                f"{100 * summary['weighted_precision']['mean']:.2f}±{100 * summary['weighted_precision']['std']:.2f} | "
                f"{100 * summary['weighted_recall']['mean']:.2f}±{100 * summary['weighted_recall']['std']:.2f} | "
                f"{100 * summary['weighted_f1']['mean']:.2f}±{100 * summary['weighted_f1']['std']:.2f} | "
                f"{100 * summary['macro_f1']['mean']:.2f}±{100 * summary['macro_f1']['std']:.2f} | "
                f"{100 * delta:+.2f} |"
            )
        lines.append("")
    lines.extend(
        [
            "### 用于混淆矩阵的五种子概率集成（完整测试集，%）",
            "",
            "| 条件 | Acc. | W-F1 |",
            "|---|---:|---:|",
        ]
    )
    for condition in CONDITIONS:
        ensemble = payload["combined"]["ensemble"]["full_test"][condition]
        lines.append(
            f"| {condition} | {100 * ensemble['accuracy']:.2f} | "
            f"{100 * ensemble['weighted_f1']:.2f} |"
        )
    lines.append("")
    lines.extend(
        [
            "## 合并与产物",
            "",
            "主角话语采用对应角色自己的掩盖模型；非主角话语对六个掩盖模型的概率取平均。因此完整测试集混淆矩阵包含 2,610 个唯一样本，不重复累计六份测试集。JSON 保存 checkpoint、逐种子/逐角色指标、集成混淆矩阵及逐样本预测；图的颜色为行归一化比例，标注为原始计数。",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate six MELD main-character Persona-holdout experiments."
    )
    parser.add_argument("--run-root", default="artifacts/outputs/meld")
    parser.add_argument("--run-prefix", default="persona_unseen_")
    parser.add_argument(
        "--expected-variant",
        choices=("full", "advanced"),
        default="full",
        help="Model variant recorded by each holdout run.",
    )
    parser.add_argument("--speakers", nargs="+", default=list(MAIN_SPEAKERS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[13, 21, 42, 87, 100])
    parser.add_argument(
        "--human-persona-file",
        default="experiments/persona_questionnaire/observer_persona_priors.json",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Inference-only batch size; does not alter checkpoint training.",
    )
    parser.add_argument(
        "--output",
        default="experiments/persona_holdout/persona_holdout_results.json",
    )
    args = parser.parse_args()
    speakers = tuple(args.speakers)
    if set(speakers) != set(MAIN_SPEAKERS) or len(speakers) != len(MAIN_SPEAKERS):
        raise ValueError(f"This experiment requires exactly {list(MAIN_SPEAKERS)}")
    human_priors, human_payload = load_persona_prior_file(
        args.human_persona_file, "meld"
    )
    missing_human = set(speakers) - set(human_priors)
    if missing_human:
        raise ValueError(f"Human Persona file is missing {sorted(missing_human)}")
    run_root = Path(args.run_root).expanduser().resolve()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    canonical_ids = None
    canonical_labels = None
    canonical_metadata = None
    probabilities: dict[str, dict[int, dict[str, np.ndarray]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    per_speaker = {}
    num_classes = None
    emotion_labels = None

    for heldout in speakers:
        seed_results = []
        run_records = []
        data_module = None
        module = None
        heldout_dataset_config = None
        heldout_model_config = None
        metadata_by_id = None
        test_loader = None
        train_distribution = None
        for seed in args.seeds:
            run_dir = run_root / f"{args.run_prefix}{heldout}" / f"seed{seed}"
            config, result, variant, actual_seed = load_run(run_dir)
            config["training"]["batch_size"] = args.batch_size
            if actual_seed != seed or variant != args.expected_variant:
                raise ValueError(f"Unexpected run metadata in {run_dir}")
            masked = config["dataset"].get("persona_mask_speakers", [])
            if masked != [heldout]:
                raise ValueError(
                    f"Run {run_dir} must mask only {heldout!r}, got {masked}"
                )
            if data_module is None:
                data_module = P2MDataModule(config, variant)
                data_module.setup("fit")
                heldout_dataset_config = config["dataset"]
                heldout_model_config = {
                    "model": config["model"],
                    variant: config.get(variant, {}),
                }
                metadata_by_id = {
                    sample["sample_id"]: sample
                    for sample in data_module.test_dataset.samples
                }
                speaker_index = data_module.data_info.speaker_names.index(heldout)
                if bool(data_module.data_info.persona_valid_mask[speaker_index]):
                    raise RuntimeError(
                        f"Held-out speaker {heldout} still has a valid prior"
                    )
                train_distribution = data_module.data_info.persona_distributions[
                    speaker_index
                ].clone()
                test_loader = data_module.test_dataloader()
                module = P2MLightningModule(
                    data_module.data_info, config, variant, seed, str(run_dir)
                )
                module.to(device).eval()
            elif config["dataset"] != heldout_dataset_config:
                raise ValueError(
                    f"Dataset configuration differs across seeds for {heldout}"
                )
            elif {
                "model": config["model"],
                variant: config.get(variant, {}),
            } != heldout_model_config:
                raise ValueError(
                    f"Model configuration differs across seeds for {heldout}"
                )
            checkpoint_path = Path(result["best_checkpoint"])
            checkpoint = torch.load(
                checkpoint_path, map_location="cpu", weights_only=False
            )
            incompatible = module.load_state_dict(
                compatible_state_dict(checkpoint), strict=False
            )
            allowed = {"model.emotion_log_priors"}
            if set(incompatible.missing_keys) - allowed or incompatible.unexpected_keys:
                raise RuntimeError(
                    f"Checkpoint mismatch for {checkpoint_path}: {incompatible}"
                )
            module.eval()
            condition_predictions = {}
            for condition in CONDITIONS:
                sample_ids, labels, condition_probabilities = predict(
                    module,
                    test_loader,
                    metadata_by_id,
                    heldout,
                    train_distribution,
                    human_priors[heldout],
                    condition,
                    device,
                )
                if canonical_ids is None:
                    canonical_ids = sample_ids
                    canonical_labels = labels
                    canonical_metadata = metadata_by_id
                    num_classes = data_module.data_info.num_emotions
                    emotion_labels = list(config["dataset"]["emotion_labels"])
                elif sample_ids != canonical_ids or not np.array_equal(
                    labels, canonical_labels
                ):
                    raise RuntimeError("Test order or labels differ across holdout runs")
                probabilities[heldout][seed][condition] = condition_probabilities
                condition_predictions[condition] = condition_probabilities.argmax(axis=1)
            target_mask = np.asarray(
                [canonical_metadata[value]["speaker"] == heldout for value in canonical_ids]
            )
            scopes = {
                "target_utterances": {
                    condition: classification_metrics(
                        canonical_labels[target_mask],
                        prediction[target_mask],
                        num_classes,
                    )
                    for condition, prediction in condition_predictions.items()
                },
                "full_test": {
                    condition: classification_metrics(
                        canonical_labels, prediction, num_classes
                    )
                    for condition, prediction in condition_predictions.items()
                },
            }
            seed_results.append({"seed": seed, "scopes": scopes})
            run_records.append(
                {
                    "seed": seed,
                    "run_dir": str(run_dir),
                    "checkpoint": str(checkpoint_path),
                    "train_emotion_distribution": train_distribution.tolist(),
                }
            )
        target_mask = np.asarray(
            [canonical_metadata[value]["speaker"] == heldout for value in canonical_ids]
        )
        seed_summary = {"target_utterances": {}, "full_test": {}}
        for scope in seed_summary:
            for condition in CONDITIONS:
                seed_summary[scope][condition] = summarize_seed_metrics(
                    seed_results, scope, condition
                )
        paired = {
            condition: summarize_paired_deltas(
                seed_results, "target_utterances", condition
            )
            for condition in CONDITIONS[1:]
        }
        ensemble = {
            condition: classification_metrics(
                canonical_labels[target_mask],
                np.stack(
                    [
                        probabilities[heldout][seed][condition]
                        for seed in args.seeds
                    ]
                )
                .mean(axis=0)
                .argmax(axis=1)[target_mask],
                num_classes,
            )
            for condition in CONDITIONS
        }
        per_speaker[heldout] = {
            "num_target_utterances": int(target_mask.sum()),
            "runs": run_records,
            "seed_results": seed_results,
            "seed_summary": seed_summary,
            "paired_deltas_vs_other": paired,
            "ensemble_target": ensemble,
        }

    sample_speakers = np.asarray(
        [canonical_metadata[value]["speaker"] for value in canonical_ids]
    )
    main_mask = np.isin(sample_speakers, speakers)
    combined_seed_results = []
    composite_by_seed = defaultdict(dict)
    for seed in args.seeds:
        for condition in CONDITIONS:
            composite_by_seed[seed][condition] = composite_probabilities(
                {
                    speaker: probabilities[speaker][seed][condition]
                    for speaker in speakers
                },
                sample_speakers,
                speakers,
            )
        combined_seed_results.append(
            {
                "seed": seed,
                "scopes": {
                    "main_characters": {
                        condition: classification_metrics(
                            canonical_labels[main_mask],
                            composite_by_seed[seed][condition]
                            .argmax(axis=1)[main_mask],
                            num_classes,
                        )
                        for condition in CONDITIONS
                    },
                    "full_test": {
                        condition: classification_metrics(
                            canonical_labels,
                            composite_by_seed[seed][condition].argmax(axis=1),
                            num_classes,
                        )
                        for condition in CONDITIONS
                    },
                },
            }
        )
    combined_summary = {}
    combined_paired = {}
    combined_ensemble = {}
    ensemble_probabilities = {}
    for scope, mask in (
        ("main_characters", main_mask),
        ("full_test", np.ones(len(canonical_ids), dtype=bool)),
    ):
        combined_summary[scope] = {
            condition: summarize_seed_metrics(
                combined_seed_results, scope, condition
            )
            for condition in CONDITIONS
        }
        combined_paired[scope] = {
            condition: summarize_paired_deltas(
                combined_seed_results, scope, condition
            )
            for condition in CONDITIONS[1:]
        }
        combined_ensemble[scope] = {}
        for condition in CONDITIONS:
            mean_probabilities = np.stack(
                [composite_by_seed[seed][condition] for seed in args.seeds]
            ).mean(axis=0)
            ensemble_probabilities[condition] = mean_probabilities
            combined_ensemble[scope][condition] = classification_metrics(
                canonical_labels[mask],
                mean_probabilities.argmax(axis=1)[mask],
                num_classes,
            )

    full_test_predictions = [
        {
            "sample_id": sample_id,
            "speaker": canonical_metadata[sample_id]["speaker"],
            "target": int(canonical_labels[index]),
            "conditions": {
                condition: {
                    "prediction": int(ensemble_probabilities[condition][index].argmax()),
                    "probabilities": ensemble_probabilities[condition][index].tolist(),
                }
                for condition in CONDITIONS
            },
        }
        for index, sample_id in enumerate(canonical_ids)
    ]
    payload = {
        "schema_version": 1,
        "experiment": "MELD six-main-character Persona holdout",
        "model_variant": args.expected_variant,
        "definition": (
            "persona-unseen: held-out character utterances remain in supervised "
            "training, but their Persona valid mask is false and training uses Other"
        ),
        "conditions": list(CONDITIONS),
        "speakers": list(speakers),
        "seeds": args.seeds,
        "inference_batch_size": args.batch_size,
        "emotion_labels": emotion_labels,
        "human_persona_file": str(Path(args.human_persona_file).resolve()),
        "human_questionnaire_diagnostics": human_payload.get("diagnostics", {}),
        "per_speaker": per_speaker,
        "combined": {
            "num_main_character_utterances": int(main_mask.sum()),
            "num_full_test_utterances": len(canonical_ids),
            "non_main_policy": "mean probabilities across the six holdout models",
            "seed_results": combined_seed_results,
            "seed_summary": combined_summary,
            "paired_deltas_vs_other": combined_paired,
            "ensemble": combined_ensemble,
            "ensemble_full_test_predictions": full_test_predictions,
        },
    }
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    output.with_suffix(".md").write_text(render_markdown(payload), encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(output),
                "combined_seed_summary": combined_summary,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
