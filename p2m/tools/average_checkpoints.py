from __future__ import annotations

import argparse
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser(description="Uniformly average compatible Lightning checkpoints")
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    checkpoints = [
        torch.load(path, map_location="cpu", weights_only=False)
        for path in args.checkpoints
    ]
    state_keys = set(checkpoints[0]["state_dict"])
    if any(set(value["state_dict"]) != state_keys for value in checkpoints[1:]):
        raise ValueError("Checkpoint state_dict keys do not match")

    averaged = {}
    for key in sorted(state_keys):
        values = [checkpoint["state_dict"][key] for checkpoint in checkpoints]
        if values[0].is_floating_point():
            averaged[key] = torch.stack([value.float() for value in values]).mean(dim=0).to(values[0].dtype)
        else:
            averaged[key] = values[-1]
    output = dict(checkpoints[-1])
    output["state_dict"] = averaged
    output["averaged_from"] = [str(Path(path).resolve()) for path in args.checkpoints]
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output, output_path)
    print(output_path)


if __name__ == "__main__":
    main()
