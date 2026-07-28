from __future__ import annotations

import argparse
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path

from p2m.data.persona_questionnaire import PERSONA_ROSTER


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the selected MELD Persona-holdout grid across free GPUs."
    )
    parser.add_argument("--config", default="configs/meld.yaml")
    parser.add_argument(
        "--run-prefix", default="plm_roberta_large_persona_unseen_"
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[13, 21, 42, 87, 100])
    parser.add_argument(
        "--speakers", nargs="+", default=list(PERSONA_ROSTER["meld"])
    )
    parser.add_argument("--gpus", nargs="+", type=int, default=list(range(6)))
    parser.add_argument(
        "--text-model-path",
        default="models/roberta-large",
    )
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument("--wandb", action="store_true")
    args = parser.parse_args()

    workdir = Path(__file__).resolve().parents[2]
    output_root = workdir / "artifacts" / "outputs" / "meld"
    log_root = workdir / "artifacts" / "logs" / "persona_holdout_v2"
    log_root.mkdir(parents=True, exist_ok=True)
    jobs: queue.Queue[tuple[str, int]] = queue.Queue()
    for seed in args.seeds:
        for speaker in args.speakers:
            metrics_path = (
                output_root
                / f"{args.run_prefix}{speaker}"
                / f"seed{seed}"
                / "metrics.json"
            )
            if args.rerun or not metrics_path.is_file():
                jobs.put((speaker, seed))
    total = jobs.qsize()
    print(f"Queued {total} Persona-holdout runs on GPUs {args.gpus}", flush=True)
    failures: list[str] = []
    lock = threading.Lock()

    def worker(gpu: int) -> None:
        while True:
            try:
                speaker, seed = jobs.get_nowait()
            except queue.Empty:
                return
            run_label = f"{args.run_prefix}{speaker}"
            command = [
                sys.executable,
                "train.py",
                "--config",
                args.config,
                "--variant",
                "advanced",
                "--run-label",
                run_label,
                "--seed",
                str(seed),
                "--persona-mask-speakers",
                speaker,
                "--text-model-path",
                args.text_model_path,
                "--text-context-window",
                "4",
                "--text-context-order",
                "distance",
                "--max-text-length",
                "256",
                "--text-pooling",
                "mean",
                "--encoder-learning-rate",
                "5e-6",
                "--batch-size",
                "8",
                "--accumulate-grad-batches",
                "4",
                "--max-epochs",
                "20",
                "--patience",
                "3",
                "--skip-test",
            ]
            if not args.wandb:
                command.append("--no-wandb")
            environment = os.environ.copy()
            environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
            environment["TOKENIZERS_PARALLELISM"] = "false"
            log_path = log_root / f"{speaker}-seed{seed}.log"
            print(
                f"[GPU {gpu}] start {speaker}/seed{seed} -> {log_path}",
                flush=True,
            )
            with log_path.open("w", encoding="utf-8") as handle:
                result = subprocess.run(
                    command,
                    cwd=workdir,
                    env=environment,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
            if result.returncode:
                with lock:
                    failures.append(f"{speaker}/seed{seed}: exit {result.returncode}")
                print(f"[GPU {gpu}] FAILED {speaker}/seed{seed}", flush=True)
            else:
                print(f"[GPU {gpu}] done {speaker}/seed{seed}", flush=True)
            jobs.task_done()

    threads = [threading.Thread(target=worker, args=(gpu,)) for gpu in args.gpus]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if failures:
        raise RuntimeError("Persona holdout failures: " + "; ".join(failures))
    print(f"Completed {total} queued runs", flush=True)


if __name__ == "__main__":
    main()
