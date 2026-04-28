"""scripts/train_modal.py — Train SmolVLA on a Modal cloud GPU.

This is the Modal counterpart to ``scripts/bootstrap_train_baseline.sh``.
The image declaration replaces the apt / Miniforge / conda steps; Modal
Volumes replace the rsync of the merged dataset and the local outputs/
directory. Training flags mirror the bash script exactly.

================================================================
QUICK START — one-time setup, then `modal run` per training job
================================================================

1) Install Modal locally and authenticate (once per machine):

       pip install modal
       modal token new        # opens browser, writes ~/.modal.toml

2) Create the two volumes (idempotent — safe to re-run):

       modal volume create so101-dataset
       modal volume create so101-outputs

3) Upload the merged dataset to the dataset volume (one-time,
   ~minutes for the ~GB merged dataset). Run from WSL where the
   data actually lives:

       modal volume put so101-dataset \\
           ~/.cache/huggingface/lerobot/local/so101_real_merged \\
           /so101_real_merged

   Verify the upload landed in the expected layout:

       modal volume ls so101-dataset /so101_real_merged/meta

   Expect to see ``info.json``, ``tasks.parquet``, ``episodes/``,
   ``stats.json``. If files landed at a different path, adjust
   ``DATASET_DIRNAME`` below or re-upload.

4) (Optional) Enable Weights & Biases logging:

       modal secret create wandb WANDB_API_KEY=<your-key>

   Then uncomment the ``secrets=[...]`` line in the @app.function
   decorator below. Without this, training runs headless and you
   read progress from `modal run`'s streaming logs.

5) Launch training:

       modal run scripts/train_modal.py             # streams logs to terminal
       modal run --detach scripts/train_modal.py    # survives laptop disconnect

6) Pull the finished checkpoints back to your laptop:

       modal volume get so101-outputs / ./modal_outputs/

   Final checkpoint will be at:
       ./modal_outputs/smolvla_real_only_baseline/checkpoints/last/

================================================================
Env-var overrides — set in your shell before `modal run`
================================================================
   MODAL_GPU         GPU type (default H100 — best speed/cost for
                     SmolVLA at batch 32). Other valid values:
                       B200, H200          — fastest, ~1.5-2x cost
                       A100-80GB, A100-40GB — ~half the speed, ~half the cost
                       L4, A10G, L40S      — cheap, slower; OK for smoke tests
                       T4                  — too small, will OOM
   MODAL_TIMEOUT     Function timeout in seconds (default 21600 = 6h)
   STEPS             Training steps (default 20000)
   BATCH_SIZE        Default 32
   LR                Default 5e-5
   NUM_WORKERS       Dataloader workers (default 4)
   SEED              RNG seed (default 1000)
   JOB_NAME          Run name (default smolvla_real_only_baseline)

Example: a quick smoke test on a cheaper GPU,

       MODAL_GPU=L4 STEPS=200 JOB_NAME=smoke modal run scripts/train_modal.py
"""

from __future__ import annotations

import os
import shlex
import subprocess

import modal

# --- Config (env-overridable, mirrors bootstrap_train_baseline.sh) ---------
DATASET_REPO_ID = "local/so101_real_merged"
DATASET_VOLUME_NAME = "so101-dataset"
OUTPUT_VOLUME_NAME = "so101-outputs"
DATASET_MOUNT = "/data"
OUTPUT_MOUNT = "/outputs"
DATASET_DIRNAME = "so101_real_merged"

GPU_TYPE = os.environ.get("MODAL_GPU", "H100")
TIMEOUT_S = int(os.environ.get("MODAL_TIMEOUT", "21600"))

STEPS = int(os.environ.get("STEPS", "20000"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "32"))
LR = os.environ.get("LR", "5e-5")
NUM_WORKERS = int(os.environ.get("NUM_WORKERS", "4"))
SEED = int(os.environ.get("SEED", "1000"))
JOB_NAME = os.environ.get("JOB_NAME", "smolvla_real_only_baseline")

# --- Image: same packages as bootstrap, no conda needed --------------------
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "git", "build-essential")
    .pip_install("lerobot[smolvla]", "wandb")
)

# --- Persistent storage ----------------------------------------------------
dataset_volume = modal.Volume.from_name(DATASET_VOLUME_NAME, create_if_missing=True)
output_volume = modal.Volume.from_name(OUTPUT_VOLUME_NAME, create_if_missing=True)

app = modal.App("so101-smolvla-baseline")


@app.function(
    image=image,
    gpu=GPU_TYPE,
    timeout=TIMEOUT_S,
    volumes={
        DATASET_MOUNT: dataset_volume,
        OUTPUT_MOUNT: output_volume,
    },
    # Uncomment after `modal secret create wandb WANDB_API_KEY=...`:
    # secrets=[modal.Secret.from_name("wandb")],
)
def train() -> None:
    import torch
    import lerobot

    dataset_root = f"{DATASET_MOUNT}/{DATASET_DIRNAME}"
    output_dir = f"{OUTPUT_MOUNT}/{JOB_NAME}"

    if not os.path.isfile(f"{dataset_root}/meta/info.json"):
        raise FileNotFoundError(
            f"Dataset not found at {dataset_root}. Upload it once with:\n"
            f"  modal volume put {DATASET_VOLUME_NAME} "
            f"~/.cache/huggingface/lerobot/{DATASET_REPO_ID} /{DATASET_DIRNAME}"
        )

    assert torch.cuda.is_available(), "CUDA not visible inside container"
    print(
        f"torch={torch.__version__}  cuda={torch.version.cuda}  "
        f"device={torch.cuda.get_device_name(0)}  "
        f"lerobot={getattr(lerobot, '__version__', 'unknown')}"
    )

    cmd = [
        "lerobot-train",
        "--policy.path=lerobot/smolvla_base",
        "--policy.push_to_hub=false",
        "--policy.device=cuda",
        "--policy.empty_cameras=2",
        f"--policy.optimizer_lr={LR}",
        "--policy.scheduler_warmup_steps=1000",
        f"--policy.scheduler_decay_steps={STEPS}",
        f"--dataset.repo_id={DATASET_REPO_ID}",
        f"--dataset.root={dataset_root}",
        '--rename_map={"observation.images.top":"observation.images.camera1"}',
        f"--batch_size={BATCH_SIZE}",
        f"--num_workers={NUM_WORKERS}",
        f"--steps={STEPS}",
        f"--seed={SEED}",
        f"--output_dir={output_dir}",
        f"--job_name={JOB_NAME}",
        "--save_checkpoint=true",
        "--save_freq=2000",
        "--log_freq=100",
    ]
    if os.environ.get("WANDB_API_KEY"):
        cmd.append("--wandb.enable=true")

    print("Running:", " ".join(shlex.quote(c) for c in cmd))
    try:
        subprocess.run(cmd, check=True)
    finally:
        # Persist whatever checkpoints made it to disk, even on crash/timeout.
        output_volume.commit()


@app.local_entrypoint()
def main() -> None:
    train.remote()
