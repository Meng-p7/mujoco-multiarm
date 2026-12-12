#!/usr/bin/env python3
"""Train ACT on the Piper pick-and-place dataset and export inference files."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

WORKING = Path("/kaggle/working")
EXPORT = WORKING / "export"
TRAIN_DIR = Path("/kaggle/tmp/mujoco_multiarm_act")
STEPS = 30_000
BATCH_SIZE = 8
CHUNK_SIZE = 50
DATASET_REVISION = "a10aeeb9b0233bb7fe3e1d78f4d67b3373b3ba04"


def run_logged(command: list[str], log_path: Path) -> float:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"$ {' '.join(command)}", flush=True)
    started = time.monotonic()
    environment = dict(os.environ)
    environment["PYTHONUNBUFFERED"] = "1"
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=environment,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(f"command failed with exit code {return_code}: {command}")
    return time.monotonic() - started


def latest_checkpoint(root: Path) -> Path:
    last = root / "checkpoints" / "last"
    if (last / "pretrained_model").is_dir():
        return last
    candidates = [
        path
        for path in root.glob("checkpoints/*")
        if path.name.isdecimal() and (path / "pretrained_model").is_dir()
    ]
    if not candidates:
        raise RuntimeError(f"no pretrained_model checkpoint found under {root}")
    return max(candidates, key=lambda path: int(path.name))


def main() -> None:
    if TRAIN_DIR.exists():
        raise FileExistsError(f"training directory already exists: {TRAIN_DIR}")
    EXPORT.mkdir(parents=True, exist_ok=False)
    gpu_names = (
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
        )
        .strip()
        .splitlines()
    )
    if not gpu_names or "T4" not in gpu_names[0]:
        raise RuntimeError(f"expected a T4 for v7, found {gpu_names}")
    print(f"GPU: {gpu_names}; dataset revision: {DATASET_REVISION}", flush=True)

    print("Installing LeRobot 0.7...", flush=True)
    run_logged(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "lerobot[dataset]==0.7.0",
            "transformers==5.22.0",
        ],
        EXPORT / "install.log",
    )

    command = [
        "lerobot-train",
        "--dataset.repo_id=dream0906/pick_and_place",
        f"--dataset.revision={DATASET_REVISION}",
        "--policy.type=act",
        f"--policy.chunk_size={CHUNK_SIZE}",
        f"--policy.n_action_steps={CHUNK_SIZE}",
        "--policy.device=cuda",
        "--policy.use_amp=true",
        "--policy.use_vae=false",
        "--policy.dropout=0.0",
        "--policy.optimizer_lr=1e-4",
        "--policy.push_to_hub=false",
        f"--output_dir={TRAIN_DIR}",
        "--job_name=mujoco_multiarm_piper_act",
        "--seed=1000",
        f"--steps={STEPS}",
        f"--batch_size={BATCH_SIZE}",
        "--num_workers=2",
        "--log_freq=100",
        "--save_checkpoint=true",
        "--save_freq=0",  # LeRobot still saves the last training step.
        "--save_checkpoint_to_hub=false",
        "--env_eval_freq=0",
        "--trackio.enable=false",
    ]
    print("Starting ACT training...", flush=True)
    duration = run_logged(command, EXPORT / "train.log")

    checkpoint = latest_checkpoint(TRAIN_DIR)
    shutil.copytree(
        checkpoint / "pretrained_model",
        EXPORT / "pretrained_model",
    )
    losses = [
        float(value)
        for value in re.findall(
            r"\bloss:([0-9.eE+-]+)",
            (EXPORT / "train.log").read_text(),
        )
    ]
    summary = {
        "dataset": "dream0906/pick_and_place",
        "dataset_revision": DATASET_REVISION,
        "gpu_names": gpu_names,
        "policy": "act",
        "steps": STEPS,
        "batch_size": BATCH_SIZE,
        "chunk_size": CHUNK_SIZE,
        "training_seconds": duration,
        "checkpoint": checkpoint.name,
        "loss_samples": len(losses),
        "first_loss": losses[0] if losses else None,
        "last_loss": losses[-1] if losses else None,
        "min_loss": min(losses) if losses else None,
    }
    (EXPORT / "training_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    shutil.rmtree(TRAIN_DIR)
    print(json.dumps(summary, indent=2), flush=True)
    print("Export complete; exiting to release the GPU.", flush=True)


if __name__ == "__main__":
    main()
