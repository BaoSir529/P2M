from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from p2m.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=("full", "no_persona", "enhanced"),
        default=("full", "no_persona"),
    )
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--devices", type=int)
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--rerun", action="store_true", help="rerun seeds that already have metrics.json")
    args = parser.parse_args()
    config = load_config(args.config)
    seeds = args.seeds or config["seeds"]
    for variant in args.variants:
        for seed in seeds:
            metrics_path = (
                Path(config["training"]["output_root"])
                / config["dataset"]["name"]
                / variant
                / f"seed{seed}"
                / "metrics.json"
            )
            if metrics_path.is_file() and not args.rerun:
                print(f"Skipping completed run: {metrics_path}", flush=True)
                continue
            command = [sys.executable, "train.py", "--config", args.config, "--variant", variant, "--seed", str(seed)]
            if args.devices is not None:
                command += ["--devices", str(args.devices)]
            if args.no_wandb:
                command.append("--no-wandb")
            print("Running:", " ".join(command), flush=True)
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
