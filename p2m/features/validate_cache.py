from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from p2m.config import load_config
from p2m.data.common import write_json
from p2m.data.meld import build_meld_manifest


MODALITIES = ("text", "audio", "visual")


def validate_split(config: dict, split: str) -> dict:
    records, _ = build_meld_manifest(config, split)
    expected_ids = [record.sample_id for record in records]
    root = Path(config["dataset"]["feature_root"]) / split
    index_path = root / "index.json"
    errors: list[str] = []
    if not index_path.is_file():
        return {"split": split, "ok": False, "errors": [f"missing index: {index_path}"]}
    index = json.loads(index_path.read_text(encoding="utf-8"))
    found_ids: list[str] = []
    dimensions = tuple(int(value) for value in config["dataset"]["feature_dims"])
    zero_vectors = [0, 0, 0]
    available = [0, 0, 0]
    rows = 0
    for shard in index.get("shards", []):
        payload = torch.load(shard["path"], map_location="cpu", weights_only=False)
        sample_ids = payload["sample_ids"]
        mask = payload["modality_mask"].bool()
        features = [payload[f"{name}_features"].float() for name in MODALITIES]
        if mask.shape != (len(sample_ids), 3):
            errors.append(f"{shard['path']}: mask shape {tuple(mask.shape)}")
        for modality, (name, feature, dimension) in enumerate(zip(MODALITIES, features, dimensions)):
            if feature.shape != (len(sample_ids), dimension):
                errors.append(f"{shard['path']}: {name} shape {tuple(feature.shape)}")
                continue
            if not torch.isfinite(feature).all():
                errors.append(f"{shard['path']}: {name} contains NaN or Inf")
            is_zero = feature.abs().sum(dim=1) == 0
            zero_vectors[modality] += int(is_zero.sum())
            available[modality] += int(mask[:, modality].sum())
            if ((~mask[:, modality]) & (~is_zero)).any():
                errors.append(f"{shard['path']}: masked {name} row is not exactly zero")
        found_ids.extend(sample_ids)
        rows += len(sample_ids)
    if found_ids != expected_ids:
        first = next(
            (index for index, pair in enumerate(zip(found_ids, expected_ids)) if pair[0] != pair[1]),
            min(len(found_ids), len(expected_ids)),
        )
        errors.append(
            f"sample order/count mismatch at row {first}: found={len(found_ids)}, expected={len(expected_ids)}"
        )
    if int(index.get("total", -1)) != len(expected_ids):
        errors.append(f"index total is {index.get('total')}, expected {len(expected_ids)}")
    return {
        "split": split,
        "ok": not errors,
        "expected_rows": len(expected_ids),
        "cached_rows": rows,
        "feature_dims": list(dimensions),
        "available": dict(zip(MODALITIES, available)),
        "zero_vectors": dict(zip(MODALITIES, zero_vectors)),
        "zero_ratios": {
            name: zero_vectors[index] / max(rows, 1) for index, name in enumerate(MODALITIES)
        },
        "signature": index.get("signature"),
        "errors": errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/meld.yaml")
    parser.add_argument(
        "--splits", nargs="+", choices=("train", "valid", "test"), default=("train", "valid", "test")
    )
    parser.add_argument("--report-root", default="reports")
    args = parser.parse_args()
    config = load_config(args.config)
    reports = [validate_split(config, split) for split in args.splits]
    result = {"ok": all(report["ok"] for report in reports), "splits": reports}
    output = Path(args.report_root) / "meld_feature_validation.json"
    write_json(output, result)
    markdown = ["# MELD feature cache validation", ""]
    for report in reports:
        markdown.extend(
            [
                f"## {report['split']}",
                "",
                f"- Status: {'PASS' if report['ok'] else 'FAIL'}",
                f"- Rows: {report.get('cached_rows', 0)}/{report.get('expected_rows', 0)}",
                f"- Dimensions: {report.get('feature_dims')}",
                f"- Available modalities: {report.get('available')}",
                f"- Zero vectors: {report.get('zero_vectors')}",
                f"- Errors: {report.get('errors')}",
                "",
            ]
        )
    output.with_suffix(".md").write_text("\n".join(markdown), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
