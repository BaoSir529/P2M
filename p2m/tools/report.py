from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from p2m.constants import IEMOCAP_EMOTIONS, MELD_EMOTIONS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", default="artifacts/outputs")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=(13, 21, 42, 87, 100))
    parser.add_argument("--variants", nargs="+", help="only aggregate these run labels")
    args = parser.parse_args()
    root = Path(args.output_root) / args.dataset
    grouped: dict[str, list[dict]] = defaultdict(list)
    for path in root.glob("*/seed*/metrics.json"):
        result = json.loads(path.read_text(encoding="utf-8"))
        if int(result["seed"]) not in args.seeds:
            continue
        if args.variants and result["variant"] not in args.variants:
            continue
        grouped[result["variant"]].append(result)
    expected_seeds = sorted(args.seeds)
    summary = {"dataset": args.dataset, "expected_seeds": expected_seeds, "variants": {}}
    for variant, runs in grouped.items():
        runs.sort(key=lambda run: int(run["seed"]))
        metric_names = sorted({key for run in runs for key in run["test"]})
        metrics = {}
        for name in metric_names:
            values = [float(run["test"][name]) for run in runs if name in run["test"]]
            metrics[name] = {"mean": float(np.mean(values)), "std": float(np.std(values)), "values": values}
        if "test/macro_f1" not in metrics:
            class_keys = [
                f"test/f1_class_{index}"
                for index in range(len(IEMOCAP_EMOTIONS if args.dataset == "iemocap" else MELD_EMOTIONS))
            ]
            if all(all(key in run["test"] for key in class_keys) for run in runs):
                values = [float(np.mean([run["test"][key] for key in class_keys])) for run in runs]
                metrics["test/macro_f1"] = {
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values)),
                    "values": values,
                    "derived_from_per_class_f1": True,
                }
        summary["variants"][variant] = {"seeds": [run["seed"] for run in runs], "metrics": metrics}
    summary["complete"] = all(
        sorted(values["seeds"]) == expected_seeds
        for variant, values in summary["variants"].items()
    ) and all(variant in summary["variants"] for variant in ("full", "no_persona"))
    summary["protocol_notes"] = (
        [
            "Features come from the legacy 100/100/512-dimensional IEMOCAP pickle.",
            "Session 5 test actors are unseen; they use the train-speaker global Persona prior.",
        ]
        if args.dataset == "iemocap"
        else [
            "valid dia110_utt7.mp4 is absent and uses text-only features.",
            "train dia125_utt3.mp4 is undecodable and uses text-only features.",
        ]
    )
    if all(variant in summary["variants"] for variant in ("full", "no_persona")):
        full = summary["variants"]["full"]["metrics"].get("test/weighted_f1", {}).get("mean")
        base = summary["variants"]["no_persona"]["metrics"].get("test/weighted_f1", {}).get("mean")
        if full is not None and base is not None:
            summary["weighted_f1_gain"] = full - base
    full_f1 = summary["variants"].get("full", {}).get("metrics", {}).get(
        "test/weighted_f1", {}
    ).get("mean")
    if full_f1 is not None:
        summary["weighted_f1_vs_full"] = {
            variant: values["metrics"]["test/weighted_f1"]["mean"] - full_f1
            for variant, values in summary["variants"].items()
            if variant != "full" and "test/weighted_f1" in values["metrics"]
        }
    path = root / "summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown = [
        f"# {args.dataset.upper()} P2M results",
        "",
        "| Variant | Seeds | ACC mean±std | W-F1 mean±std | Macro-F1 mean±std |",
        "|---|---|---:|---:|---:|",
    ]
    for variant, values in sorted(summary["variants"].items()):
        metrics = values["metrics"]
        accuracy = metrics.get("test/acc")
        weighted_f1 = metrics.get("test/weighted_f1")
        macro_f1 = metrics.get("test/macro_f1")
        accuracy_text = f"{accuracy['mean'] * 100:.2f}±{accuracy['std'] * 100:.2f}" if accuracy else "–"
        f1_text = f"{weighted_f1['mean'] * 100:.2f}±{weighted_f1['std'] * 100:.2f}" if weighted_f1 else "–"
        macro_text = f"{macro_f1['mean'] * 100:.2f}±{macro_f1['std'] * 100:.2f}" if macro_f1 else "–"
        markdown.append(
            f"| {variant} | {', '.join(map(str, values['seeds']))} | "
            f"{accuracy_text} | {f1_text} | {macro_text} |"
        )
    if "weighted_f1_gain" in summary:
        markdown.extend(["", f"Full − no_persona W-F1: {summary['weighted_f1_gain'] * 100:.2f} points."])
    for variant, gain in summary.get("weighted_f1_vs_full", {}).items():
        if variant != "no_persona":
            markdown.append(f"{variant} − full W-F1: {gain * 100:+.2f} points.")
    labels = IEMOCAP_EMOTIONS if args.dataset == "iemocap" else MELD_EMOTIONS
    markdown.extend(["", "## Per-class F1", "", "| Variant | " + " | ".join(labels) + " |", "|---|" + "---:|" * len(labels)])
    for variant, values in sorted(summary["variants"].items()):
        cells = []
        for index in range(len(labels)):
            metric = values["metrics"].get(f"test/f1_class_{index}")
            cells.append(f"{metric['mean'] * 100:.2f}±{metric['std'] * 100:.2f}" if metric else "–")
        markdown.append(f"| {variant} | " + " | ".join(cells) + " |")
    markdown.extend(["", "## Protocol notes", ""])
    markdown.extend(f"- {note}" for note in summary["protocol_notes"])
    if not summary["complete"]:
        markdown.extend(["", f"Warning: results are incomplete; expected seeds are {expected_seeds}."])
    (root / "summary.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
