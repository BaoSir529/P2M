from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np


matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402

from p2m.tools.plot_persona_holdout_by_character import render_figure
from p2m.tools.plot_unseen_confusion import LABEL_ABBREVIATIONS, sha256_file


EXPECTED_SPEAKERS = ("chandler", "joey", "monica", "phoebe", "rachel", "ross")
EXPECTED_CONDITIONS = ("other", "train_history", "human_b5")


def metrics_from_confusion(matrix: np.ndarray) -> dict:
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    true_positive = np.diag(matrix)
    precision = np.divide(
        true_positive,
        predicted,
        out=np.zeros_like(true_positive, dtype=np.float64),
        where=predicted != 0,
    )
    recall = np.divide(
        true_positive,
        support,
        out=np.zeros_like(true_positive, dtype=np.float64),
        where=support != 0,
    )
    f1 = np.divide(
        2.0 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) != 0,
    )
    total = int(matrix.sum())
    weighted_f1 = float(np.dot(f1, support) / total) if total else 0.0
    macro_f1 = float(f1.mean()) if len(f1) else 0.0
    accuracy = float(true_positive.sum() / total) if total else 0.0
    return {
        "num_samples": total,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "f1": f1.tolist(),
        "support": support.astype(np.int64).tolist(),
    }


def validate_and_combine(source_path: Path) -> tuple[dict, dict]:
    source_path = source_path.expanduser().resolve()
    source = json.loads(source_path.read_text(encoding="utf-8"))
    labels = source.get("emotion_labels")
    if not isinstance(labels, list) or len(labels) != 7 or len(set(labels)) != 7:
        raise ValueError("emotion_labels must contain seven unique labels")
    if tuple(source.get("speaker_order", ())) != EXPECTED_SPEAKERS:
        raise ValueError("Unexpected speaker_order")
    if tuple(source.get("condition_order", ())) != EXPECTED_CONDITIONS:
        raise ValueError("Unexpected condition_order")

    combined = {
        condition: np.zeros((len(labels), len(labels)), dtype=np.int64)
        for condition in EXPECTED_CONDITIONS
    }
    checks = []
    for speaker in EXPECTED_SPEAKERS:
        speaker_record = source["speakers"][speaker]
        expected_n = int(speaker_record["num_target_utterances"])
        reference_support = None
        for condition in EXPECTED_CONDITIONS:
            record = speaker_record["conditions"][condition]
            raw_array = np.asarray(record["confusion_matrix"])
            if raw_array.shape != (len(labels), len(labels)):
                raise ValueError(f"{speaker}/{condition}: matrix is not 7x7")
            if not np.all(np.isfinite(raw_array)) or not np.all(raw_array >= 0):
                raise ValueError(f"{speaker}/{condition}: invalid matrix value")
            if not np.all(raw_array == np.floor(raw_array)):
                raise ValueError(f"{speaker}/{condition}: counts must be integers")
            matrix = raw_array.astype(np.int64)
            calculated = metrics_from_confusion(matrix)
            support = np.asarray(calculated["support"], dtype=np.int64)
            normalized = np.divide(
                matrix,
                support[:, None],
                out=np.zeros(matrix.shape, dtype=np.float64),
                where=support[:, None] != 0,
            )
            if calculated["num_samples"] != expected_n:
                raise ValueError(f"{speaker}/{condition}: sample total mismatch")
            if int(record["num_samples"]) != expected_n:
                raise ValueError(f"{speaker}/{condition}: num_samples mismatch")
            if not np.array_equal(np.asarray(record["row_support"]), support):
                raise ValueError(f"{speaker}/{condition}: row_support mismatch")
            if not np.allclose(
                np.asarray(record["row_normalized"], dtype=np.float64),
                normalized,
                rtol=0.0,
                atol=1e-12,
            ):
                raise ValueError(f"{speaker}/{condition}: row_normalized mismatch")
            if not np.isclose(float(record["accuracy"]), calculated["accuracy"], atol=1e-12):
                raise ValueError(f"{speaker}/{condition}: accuracy mismatch")
            if not np.isclose(
                float(record["weighted_f1"]), calculated["weighted_f1"], atol=1e-12
            ):
                raise ValueError(f"{speaker}/{condition}: weighted_f1 mismatch")
            if reference_support is None:
                reference_support = support
            elif not np.array_equal(reference_support, support):
                raise ValueError(f"{speaker}: true-label supports differ by condition")
            combined[condition] += matrix
            checks.append(
                {
                    "speaker": speaker,
                    "condition": condition,
                    "num_samples": expected_n,
                    "accuracy": calculated["accuracy"],
                    "weighted_f1": calculated["weighted_f1"],
                    "passed": True,
                }
            )

    conditions = {}
    reference_support = None
    for condition, matrix in combined.items():
        calculated = metrics_from_confusion(matrix)
        support = np.asarray(calculated["support"], dtype=np.int64)
        normalized = np.divide(
            matrix,
            support[:, None],
            out=np.zeros(matrix.shape, dtype=np.float64),
            where=support[:, None] != 0,
        )
        if reference_support is None:
            reference_support = support
        elif not np.array_equal(reference_support, support):
            raise ValueError("Combined true-label supports differ by condition")
        conditions[condition] = {
            "title": source["speakers"][EXPECTED_SPEAKERS[0]]["conditions"][condition][
                "title"
            ],
            **calculated,
            "confusion_matrix": matrix.tolist(),
            "row_normalized": normalized.tolist(),
        }

    per_speaker = {}
    for speaker in EXPECTED_SPEAKERS:
        source_record = source["speakers"][speaker]
        condition_scores = {
            condition: float(source_record["conditions"][condition]["weighted_f1"])
            for condition in EXPECTED_CONDITIONS
        }
        per_speaker[speaker] = {
            "display_name": source_record["display_name"],
            "num_target_utterances": int(source_record["num_target_utterances"]),
            "weighted_f1": condition_scores,
            "human_minus_other": condition_scores["human_b5"] - condition_scores["other"],
        }

    validation = {
        "valid": True,
        "scope": "internal consistency of JSON; source workbook was not available",
        "source_json": str(source_path),
        "source_json_sha256": sha256_file(source_path),
        "num_speakers": len(EXPECTED_SPEAKERS),
        "num_conditions": len(EXPECTED_CONDITIONS),
        "num_matrices": len(checks),
        "checks": checks,
    }
    result = {
        "schema_version": 1,
        "description": "Sum of the six disjoint MELD main-character target confusion matrices.",
        "source_json": str(source_path),
        "source_json_sha256": sha256_file(source_path),
        "emotion_labels": labels,
        "speaker_order": list(EXPECTED_SPEAKERS),
        "condition_order": list(EXPECTED_CONDITIONS),
        "num_unique_utterances": int(sum(source["speakers"][s]["num_target_utterances"] for s in EXPECTED_SPEAKERS)),
        "per_speaker": per_speaker,
        "conditions": conditions,
    }
    return validation, result


def write_combined_csv(result: dict, path: Path) -> None:
    labels = result["emotion_labels"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("condition", "true_label", "predicted_label", "count", "row_normalized"),
        )
        writer.writeheader()
        for condition in result["condition_order"]:
            record = result["conditions"][condition]
            for i, true_label in enumerate(labels):
                for j, predicted_label in enumerate(labels):
                    writer.writerow(
                        {
                            "condition": condition,
                            "true_label": true_label,
                            "predicted_label": predicted_label,
                            "count": record["confusion_matrix"][i][j],
                            "row_normalized": format(record["row_normalized"][i][j], ".12g"),
                        }
                    )


def write_summary(result: dict, path: Path) -> None:
    lines = [
        "# MELD 主角人格掩盖实验",
        "",
        "## 实验思路",
        "",
        "该实验检验人格编码器能否把训练期间未作为独立人格建模的角色，在推理时通过外部提供的 B5 特征重新定位到已学习的人格空间。六位 MELD 主角依次作为人格层面的 unseen speaker，每次仅掩盖一位角色，其他设置保持一致。",
        "",
        "## 实验做法",
        "",
        "1. 每轮选择 Chandler、Joey、Monica、Phoebe、Rachel 或 Ross 中的一位作为掩盖角色。",
        "2. 保留该角色的训练话语用于情绪识别训练，但不向模型提供其独立人格先验，将其人格身份及 B5 表示统一映射为 `Other`。因此这里测试的是人格信息缺失，而不是删掉该角色的训练样本。",
        "3. 测试时保持模型参数和多模态输入不变，只替换该角色的人格输入，分别比较三种条件：`Other` 使用训练时的泛化人格；`Train History` 使用由训练集历史情绪频率估计的 B5；`Human B5` 使用人工问卷标注得到的 B5。",
        "4. 每种条件只统计当前掩盖角色在 MELD 测试集中的话语，依据原始 7 类混淆矩阵计算 Accuracy、Precision、Recall、Macro-F1 和 Weighted-F1。",
        "5. 六位主角的目标话语互不重叠，因此合并结果通过逐元素相加六张混淆矩阵后重新计算指标，而不是对六个角色的 W-F1 做平均。",
        "",
        "## 逐角色结果",
        "",
        "下表数值均为 W-F1（%）。当前数据文件为每个条件提供一张最终混淆矩阵，没有逐 seed 结果，因此报告单值，不附加无法验证的标准差。",
        "",
        "| 掩盖角色 | 测试话语数 | Other | Train History | Human B5 | Human−Other |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for speaker in result["speaker_order"]:
        record = result["per_speaker"][speaker]
        scores = record["weighted_f1"]
        lines.append(
            f"| {speaker} | {record['num_target_utterances']} | "
            f"{scores['other'] * 100:.2f} | {scores['train_history'] * 100:.2f} | "
            f"{scores['human_b5'] * 100:.2f} | {record['human_minus_other'] * 100:+.2f} |"
        )
    lines.extend([
        "",
        "## 六位主角合并结果",
        "",
        f"合并对象：Chandler、Joey、Monica、Phoebe、Rachel 和 Ross，共 {result['num_unique_utterances']} 条互不重叠的目标话语。",
        "",
        "| 条件 | 样本数 | Accuracy (%) | Macro-F1 (%) | Weighted-F1 (%) |",
        "|---|---:|---:|---:|---:|",
    ])
    for condition in result["condition_order"]:
        record = result["conditions"][condition]
        lines.append(
            f"| {record['title']} | {record['num_samples']} | "
            f"{record['accuracy'] * 100:.2f} | {record['macro_f1'] * 100:.2f} | "
            f"{record['weighted_f1'] * 100:.2f} |"
        )
    lines.extend([
        "",
        "Human B5 相比 Other 的合并 W-F1 提升为 "
        f"{(result['conditions']['human_b5']['weighted_f1'] - result['conditions']['other']['weighted_f1']) * 100:+.2f} 个百分点；"
        "相比 Train History 提升为 "
        f"{(result['conditions']['human_b5']['weighted_f1'] - result['conditions']['train_history']['weighted_f1']) * 100:+.2f} 个百分点。",
        "",
        "## 合并后的各类别结果",
        "",
    ])
    for condition in result["condition_order"]:
        record = result["conditions"][condition]
        lines.extend(
            [
                f"### {record['title']}",
                "",
                "| 类别 | Precision (%) | Recall (%) | F1 (%) | Support |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for index, label in enumerate(result["emotion_labels"]):
            lines.append(
                f"| {label} | {record['precision'][index] * 100:.2f} | "
                f"{record['recall'][index] * 100:.2f} | {record['f1'][index] * 100:.2f} | "
                f"{record['support'][index]} |"
            )
        lines.append("")
    lines.extend([
        "## 数据与计算说明",
        "",
        "- 情绪标签顺序为：neutral、joy、surprise、anger、sadness、disgust、fear。",
        "- 图中颜色使用真实类别方向的行归一化比例，格内数字为原始计数。",
        "- 全部 18 张角色级矩阵的样本数、行支持度、归一化值、Accuracy 和 Weighted-F1 均已由计数重新计算并通过一致性检查。",
        "- JSON 声明的来源工作簿 `18_confusion_matrices_PRWF1(1).xlsx` 当前不在工程中，因此这里只能确认 JSON 内部自洽，不能声明已与原工作簿逐格核对。",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def render_combined(result: dict, png_path: Path, eps_path: Path, dpi: int) -> None:
    labels = result["emotion_labels"]
    ticks = [LABEL_ABBREVIATIONS.get(label.lower(), label[:3].title()) for label in labels]
    cmap = plt.get_cmap("Blues")
    norm = Normalize(0.0, 1.0)
    with plt.rc_context({"font.family": "serif", "font.serif": ["DejaVu Serif"], "ps.fonttype": 42}):
        figure = plt.figure(figsize=(10.8, 3.65), facecolor="white")
        grid = figure.add_gridspec(
            1, 4, width_ratios=(1.0, 1.0, 1.0, 0.035),
            left=0.065, right=0.94, bottom=0.16, top=0.85, wspace=0.22,
        )
        axes = [figure.add_subplot(grid[0, index]) for index in range(3)]
        coordinates = np.arange(len(labels) + 1)
        for axis, condition in zip(axes, result["condition_order"]):
            record = result["conditions"][condition]
            normalized = np.asarray(record["row_normalized"])
            raw = np.asarray(record["confusion_matrix"])
            axis.pcolormesh(
                coordinates, coordinates, normalized, cmap=cmap, norm=norm,
                edgecolors="white", linewidth=0.4, shading="flat"
            )
            axis.set_xlim(0, len(labels))
            axis.set_ylim(len(labels), 0)
            axis.set_aspect("equal")
            axis.set_xticks(np.arange(len(labels)) + 0.5, ticks, fontsize=7)
            axis.set_yticks(np.arange(len(labels)) + 0.5, ticks, fontsize=7)
            axis.set_title(
                f"{record['title']}\nACC={record['accuracy']*100:.2f}%, W-F1={record['weighted_f1']*100:.2f}%",
                fontsize=9,
            )
            for i in range(len(labels)):
                for j in range(len(labels)):
                    axis.text(j + 0.5, i + 0.5, str(raw[i, j]), ha="center", va="center",
                              fontsize=6, color="white" if normalized[i, j] >= 0.5 else "black")
        figure.supxlabel("Predicted label", fontsize=9)
        figure.supylabel("True label", fontsize=9)
        color_axis = figure.add_subplot(grid[0, 3])
        color_edges = np.linspace(0.0, 1.0, 65)
        color_centers = (color_edges[:-1] + color_edges[1:]) / 2.0
        color_axis.pcolormesh(
            np.asarray([0.0, 1.0]), color_edges, color_centers[:, None],
            cmap=cmap, norm=norm, shading="flat", edgecolors="face", linewidth=0.0,
        )
        color_axis.set_xlim(0.0, 1.0)
        color_axis.set_ylim(0.0, 1.0)
        color_axis.set_xticks([])
        color_axis.set_yticks((0.0, 0.5, 1.0))
        color_axis.yaxis.tick_right()
        color_axis.yaxis.set_label_position("right")
        color_axis.set_ylabel("Row-normalized proportion", fontsize=8)
        figure.savefig(png_path, dpi=dpi, facecolor="white")
        figure.savefig(eps_path, format="eps", dpi=dpi, facecolor="white")
        plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-json", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--dpi", type=int, default=400)
    args = parser.parse_args()
    source_path = args.source_json.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    validation, combined = validate_and_combine(source_path)
    (output_dir / "validation_report.json").write_text(
        json.dumps(validation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "combined_results.json").write_text(
        json.dumps(combined, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_combined_csv(combined, output_dir / "combined_confusion.csv")
    write_summary(combined, output_dir / "combined_results.md")
    source = json.loads(source_path.read_text(encoding="utf-8"))
    render_figure(
        source,
        output_dir / "per_character_confusion_new.eps",
        output_dir / "per_character_confusion_new.png",
        dpi=args.dpi,
        compact_paper=True,
    )
    render_combined(
        combined,
        output_dir / "combined_confusion.png",
        output_dir / "combined_confusion.eps",
        args.dpi,
    )
    print(json.dumps({"valid": True, "num_unique_utterances": combined["num_unique_utterances"],
                      "output_dir": str(output_dir)}, indent=2))


if __name__ == "__main__":
    main()
