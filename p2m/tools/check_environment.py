from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def check_writable(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path, prefix=".p2m-check-"):
            return True
    except OSError:
        return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--model-root", default="models")
    parser.add_argument("--cache-root", default="artifacts")
    parser.add_argument("--wandb-entity")
    parser.add_argument("--report-root", default="reports")
    parser.add_argument("--expected-gpus", type=int, default=1)
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    report: dict = {"ok": True, "checks": {}, "versions": {"python": platform.python_version()}}
    errors: list[str] = []
    try:
        import av
        import pytorch_lightning
        import torch
        import torchaudio
        import torchmetrics
        import torchvision
        import transformers
        import wandb

        report["versions"].update(
            {
                "torch": torch.__version__,
                "torchvision": torchvision.__version__,
                "torchaudio": torchaudio.__version__,
                "pytorch_lightning": pytorch_lightning.__version__,
                "torchmetrics": torchmetrics.__version__,
                "transformers": transformers.__version__,
                "wandb": wandb.__version__,
                "av": av.__version__,
            }
        )
        report["checks"]["cuda"] = {
            "available": torch.cuda.is_available(),
            "version": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "device_count": torch.cuda.device_count(),
            "devices": [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())],
        }
        if not torch.cuda.is_available():
            errors.append("CUDA is not available")
        elif torch.cuda.device_count() != args.expected_gpus:
            errors.append(
                f"GPU count mismatch: expected {args.expected_gpus}, found {torch.cuda.device_count()}"
            )
        from transformers import AutoFeatureExtractor, AutoModel, AutoTokenizer, HubertModel
        from torchvision.models import resnet18

        model_root = Path(args.model_root)
        roberta_path = model_root / "roberta-base"
        hubert_path = model_root / "hubert-base-ls960"
        resnet_path = model_root / "resnet18/resnet18.pth"
        tokenizer = AutoTokenizer.from_pretrained(roberta_path, local_files_only=True)
        roberta = AutoModel.from_pretrained(roberta_path, local_files_only=True)
        processor = AutoFeatureExtractor.from_pretrained(hubert_path, local_files_only=True)
        hubert = HubertModel.from_pretrained(hubert_path, local_files_only=True)
        visual = resnet18()
        visual.load_state_dict(torch.load(resnet_path, map_location="cpu", weights_only=True), strict=True)
        report["checks"]["models"] = {
            "roberta": {"tokenizer": type(tokenizer).__name__, "hidden_size": roberta.config.hidden_size},
            "hubert": {"processor": type(processor).__name__, "hidden_size": hubert.config.hidden_size},
            "resnet18": "ok",
        }
        del roberta, hubert, visual
        media_sample = Path(args.data_root) / "MELD/train/dia0_utt0.mp4"
        with av.open(media_sample) as container:
            video_ok = any(True for _ in container.decode(video=0))
        with av.open(media_sample) as container:
            audio_ok = any(True for _ in container.decode(audio=0))
        report["checks"]["media_decode"] = {
            "sample": str(media_sample),
            "video": video_ok,
            "audio": audio_ok,
        }
        if not video_ok or not audio_ok:
            errors.append(f"Failed to decode environment-check media sample: {media_sample}")
        if args.wandb_entity:
            api = wandb.Api(timeout=15)
            viewer = api.viewer
            entity = viewer.get("entity") if isinstance(viewer, dict) else getattr(viewer, "entity", None)
            report["checks"]["wandb"] = {
                "api_key_configured": bool(api.api_key),
                "authenticated": bool(viewer),
                "entity": entity,
                "expected_entity": args.wandb_entity,
            }
            if not viewer or entity != args.wandb_entity:
                errors.append(f"W&B entity mismatch: expected {args.wandb_entity}, found {entity}")
        else:
            report["checks"]["wandb"] = {
                "skipped": True,
                "reason": "Pass --wandb-entity to verify an online account.",
            }
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    report["checks"]["ffmpeg"] = {"ffmpeg": ffmpeg, "ffprobe": ffprobe}
    if not ffmpeg or not ffprobe:
        errors.append("ffmpeg/ffprobe is unavailable")
    data_root = Path(args.data_root)
    cache_root = Path(args.cache_root)
    report["checks"]["filesystem"] = {
        "data_root_exists": data_root.is_dir(),
        "model_root_exists": Path(args.model_root).is_dir(),
        "data_root_readable": os.access(data_root, os.R_OK),
        "model_root_readable": os.access(Path(args.model_root), os.R_OK),
        "cache_root_writable": check_writable(cache_root),
    }
    filesystem = report["checks"]["filesystem"]
    if not all(filesystem.values()):
        errors.append("Required data/model/cache paths are unavailable")
    report["errors"] = errors
    report["ok"] = not errors
    report_root = Path(args.report_root)
    report_root.mkdir(parents=True, exist_ok=True)
    with (report_root / "environment_check.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    (report_root / "environment_lock.txt").write_text(freeze, encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
