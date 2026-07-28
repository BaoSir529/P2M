from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import numpy as np

from p2m.config import load_config
from p2m.data.common import write_json, write_jsonl
from p2m.data.iemocap import load_iemocap, split_iemocap_train_ids
from p2m.data.meld import build_meld_manifest


def probe_media(path: str) -> dict:
    result = {"path": path, "container_ok": False, "audio_ok": False, "video_ok": False, "error": None}
    try:
        with av.open(path) as container:
            result["container_ok"] = True
            result["duration"] = float(container.duration / av.time_base) if container.duration else None
            result["audio_streams"] = len(container.streams.audio)
            result["video_streams"] = len(container.streams.video)
            if container.streams.video:
                for frame in container.decode(video=0):
                    frame.to_ndarray(format="rgb24")
                    result["video_ok"] = True
                    break
        with av.open(path) as container:
            if container.streams.audio:
                for frame in container.decode(audio=0):
                    if np.asarray(frame.to_ndarray()).size:
                        result["audio_ok"] = True
                        break
    except Exception as exc:  # media failures are data, not program failures
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def audit_meld(config: dict, probe: bool, media_workers: int = 16) -> dict:
    report: dict = {"dataset": "meld", "splits": {}, "warnings": []}
    manifest_root = Path(config["dataset"]["manifest_root"])
    for split in ("train", "valid", "test"):
        records, warnings = build_meld_manifest(config, split)
        write_jsonl(manifest_root / f"meld_{split}.jsonl", (record.to_dict() for record in records))
        media_results = []
        if probe:
            paths = [record.video_path for record in records if record.has_video]
            with ThreadPoolExecutor(max_workers=media_workers) as executor:
                for index, item in enumerate(executor.map(probe_media, paths), start=1):
                    media_results.append(item)
                    if index % 500 == 0 or index == len(paths):
                        print(f"[{split}] probed {index}/{len(paths)} media files", flush=True)
        broken_audio = [item["path"] for item in media_results if not item["audio_ok"]]
        broken_video = [item["path"] for item in media_results if not item["video_ok"]]
        report["splits"][split] = {
            "conversations": len({record.conversation_id for record in records}),
            "utterances": len(records),
            "speakers": len({record.speaker for record in records}),
            "emotion_counts": dict(Counter(record.emotion_id for record in records)),
            "missing_media": [record.video_path for record in records if not record.has_video],
            "probed_media": len(media_results),
            "broken_audio": broken_audio,
            "broken_video": broken_video,
        }
        report["warnings"].extend(warnings)
    return report


def audit_iemocap(config: dict) -> dict:
    dataset_cfg = config["dataset"]
    bundle = load_iemocap(dataset_cfg["pickle_path"])
    train_ids, valid_ids = split_iemocap_train_ids(
        bundle, dataset_cfg.get("split_seed", 42), dataset_cfg.get("validation_ratio", 0.1)
    )

    def describe(keys: set[str]) -> dict:
        utterances = sum(len(bundle.video_ids[key]) for key in keys)
        actors = {
            f"{key[:5]}{speaker}"
            for key in keys
            for speaker in bundle.speakers[key]
        }
        labels = Counter(int(label) for key in keys for label in bundle.labels[key])
        return {"conversations": len(keys), "utterances": utterances, "actors": sorted(actors), "labels": dict(labels)}

    first = next(iter(sorted(bundle.train_ids)))
    return {
        "dataset": "iemocap",
        "feature_dims": {
            "text": len(bundle.text_features[first][0]),
            "audio": len(bundle.audio_features[first][0]),
            "visual": len(bundle.visual_features[first][0]),
        },
        "splits": {
            "train": describe(train_ids),
            "valid": describe(valid_ids),
            "test": describe(set(bundle.test_ids)),
        },
        "train_test_actor_overlap": sorted(
            set(describe(train_ids)["actors"]) & set(describe(set(bundle.test_ids))["actors"])
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("meld", "iemocap"), required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--skip-media-decode", action="store_true")
    parser.add_argument("--media-workers", type=int, default=16)
    parser.add_argument("--report-root", default="reports")
    args = parser.parse_args()
    config = load_config(args.config)
    report = (
        audit_meld(config, not args.skip_media_decode, args.media_workers)
        if args.dataset == "meld"
        else audit_iemocap(config)
    )
    path = Path(args.report_root) / f"{args.dataset}_audit.json"
    write_json(path, report)
    markdown = [f"# {args.dataset.upper()} data audit", ""]
    for split, values in report.get("splits", {}).items():
        markdown.extend(
            [
                f"## {split}",
                "",
                f"- Conversations: {values['conversations']}",
                f"- Utterances: {values['utterances']}",
            ]
        )
        if "missing_media" in values:
            markdown.extend(
                [
                    f"- Probed media: {values['probed_media']}",
                    f"- Missing media: {len(values['missing_media'])}",
                    f"- Broken audio: {len(values['broken_audio'])}",
                    f"- Broken video: {len(values['broken_video'])}",
                ]
            )
        markdown.append("")
    markdown.append("```json")
    markdown.append(json.dumps(report, ensure_ascii=False, indent=2))
    markdown.append("```")
    path.with_suffix(".md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
