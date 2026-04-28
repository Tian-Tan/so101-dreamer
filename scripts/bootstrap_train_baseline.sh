#!/usr/bin/env bash
# bootstrap_train_baseline.sh
#
# One-shot setup + train script for the SmolVLA real-only baseline on a fresh
# Ubuntu server with an NVIDIA GPU. Run this as the first command on the new
# machine; it does *everything*:
#
#   1. Verifies the GPU and the merged dataset are present.
#   2. Installs apt dependencies (ffmpeg, build tools, ...).
#   3. Installs Miniforge3 (skipped if already installed).
#   4. Creates a Python 3.12 conda env named "lerobot" and pip-installs
#      lerobot[smolvla] into it.
#   5. Logs into Hugging Face Hub if HF_TOKEN is set.
#   6. Launches `lerobot-train` for 20k steps, batch 32, lr 5e-5 against the
#      local merged dataset, matching the baseline spec in CLAUDE.md.
#
# The script is idempotent — re-running after a successful install just
# re-launches training (so you can tweak STEPS/BATCH_SIZE/LR via env vars and
# re-invoke without rebuilding the env).
#
# ---------------------------------------------------------------------------
# Required:
#   * Ubuntu 22.04 / 24.04 with sudo (or run as root).
#   * NVIDIA driver installed (`nvidia-smi` must work). The CUDA runtime is
#     bundled by the pip-installed PyTorch wheel, so no system CUDA toolkit
#     is needed.
#   * The merged dataset present on disk. By default we look for it at
#     $HOME/.cache/huggingface/lerobot/local/so101_real_merged/. To bring it
#     over from your dev machine:
#
#       rsync -avh --progress \
#         devbox:.cache/huggingface/lerobot/local/so101_real_merged/ \
#         $HOME/.cache/huggingface/lerobot/local/so101_real_merged/
#
# Optional env vars (all have sensible defaults):
#   DATASET_ROOT     Path to the merged dataset directory.
#   OUTPUT_DIR       Where checkpoints/logs go.
#   STEPS            Training steps (default 20000).
#   BATCH_SIZE       (default 32)
#   LR               Peak learning rate (default 5e-5).
#   NUM_WORKERS      Dataloader workers (default 4).
#   SEED             RNG seed (default 1000).
#   JOB_NAME         Run name (default smolvla_real_only_baseline).
#   CONDA_ENV_NAME   Conda env name (default lerobot).
#   PYTHON_VERSION   Python version for the env (default 3.12).
#   HF_TOKEN         Hugging Face token. Required if smolvla_base or its
#                    dependencies are gated for your account.
#   WANDB_API_KEY    If set, enables wandb logging.
#
# Usage:
#   chmod +x scripts/bootstrap_train_baseline.sh
#   ./scripts/bootstrap_train_baseline.sh
#
# Tip: wrap the invocation in tmux/screen so the SSH session can drop:
#   tmux new -s train './scripts/bootstrap_train_baseline.sh 2>&1 | tee train.log'
# ---------------------------------------------------------------------------

set -euo pipefail

# --- Config -----------------------------------------------------------------
DATASET_REPO_ID="local/so101_real_merged"
LEROBOT_HOME_DEFAULT="$HOME/.cache/huggingface/lerobot"
DATASET_ROOT="${DATASET_ROOT:-$LEROBOT_HOME_DEFAULT/$DATASET_REPO_ID}"
OUTPUT_DIR="${OUTPUT_DIR:-$HOME/so101_baseline/outputs/smolvla_real_only}"
STEPS="${STEPS:-20000}"
BATCH_SIZE="${BATCH_SIZE:-32}"
LR="${LR:-5e-5}"
NUM_WORKERS="${NUM_WORKERS:-4}"
SEED="${SEED:-1000}"
JOB_NAME="${JOB_NAME:-smolvla_real_only_baseline}"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-lerobot}"
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"
MINIFORGE_DIR="${MINIFORGE_DIR:-$HOME/miniforge3}"

WANDB_ENABLE="false"
[[ -n "${WANDB_API_KEY:-}" ]] && WANDB_ENABLE="true"

SUDO=""
if [[ "$(id -u)" -ne 0 ]]; then
    SUDO="sudo"
fi

log() { printf '\n[bootstrap %s] %s\n' "$(date +%H:%M:%S)" "$*"; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

# --- 1. GPU check -----------------------------------------------------------
log "Checking NVIDIA GPU"
command -v nvidia-smi >/dev/null \
    || die "nvidia-smi not found. Install the NVIDIA driver before running this script."
nvidia-smi -L \
    || die "nvidia-smi exited non-zero. Driver/runtime issue — fix before continuing."

# --- 2. Dataset check (fail early before installing anything) ---------------
log "Checking dataset at $DATASET_ROOT"
if [[ ! -f "$DATASET_ROOT/meta/info.json" ]]; then
    die "Merged dataset not found at $DATASET_ROOT (missing meta/info.json).
Either set DATASET_ROOT=/path/to/dataset, or copy the dataset into place, e.g.:
    rsync -avh --progress \\
        devbox:.cache/huggingface/lerobot/local/so101_real_merged/ \\
        $DATASET_ROOT/"
fi

# --- 3. apt deps ------------------------------------------------------------
log "Installing apt dependencies (curl, git, ffmpeg, build-essential)"
$SUDO apt-get update -y
$SUDO DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    ca-certificates curl git ffmpeg build-essential

# --- 4. Miniforge -----------------------------------------------------------
if [[ ! -x "$MINIFORGE_DIR/bin/conda" ]]; then
    log "Installing Miniforge3 -> $MINIFORGE_DIR"
    INSTALLER="$(mktemp -t miniforge.XXXXXX.sh)"
    arch="$(uname -m)"
    curl -fsSL -o "$INSTALLER" \
        "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-${arch}.sh"
    bash "$INSTALLER" -b -p "$MINIFORGE_DIR"
    rm -f "$INSTALLER"
else
    log "Miniforge3 already at $MINIFORGE_DIR"
fi

# Activate conda for the rest of the script.
# shellcheck disable=SC1091
source "$MINIFORGE_DIR/etc/profile.d/conda.sh"

# --- 5. Conda env -----------------------------------------------------------
if conda env list | awk '{print $1}' | grep -qx "$CONDA_ENV_NAME"; then
    log "Conda env '$CONDA_ENV_NAME' already exists"
else
    log "Creating conda env '$CONDA_ENV_NAME' (python=$PYTHON_VERSION)"
    conda create -y -n "$CONDA_ENV_NAME" "python=$PYTHON_VERSION" pip
fi
conda activate "$CONDA_ENV_NAME"

# --- 6. lerobot install -----------------------------------------------------
if python -c 'import lerobot, lerobot.policies.smolvla.modeling_smolvla' 2>/dev/null; then
    log "lerobot[smolvla] already installed in '$CONDA_ENV_NAME'"
else
    log "Installing lerobot[smolvla] (this may take several minutes)"
    python -m pip install --upgrade pip
    python -m pip install "lerobot[smolvla]"
fi

if [[ "$WANDB_ENABLE" == "true" ]] && ! python -c 'import wandb' 2>/dev/null; then
    log "Installing wandb (WANDB_API_KEY detected)"
    python -m pip install wandb
fi

# --- 7. HF login (optional) -------------------------------------------------
if [[ -n "${HF_TOKEN:-}" ]]; then
    log "Logging into Hugging Face Hub"
    python - <<'PY'
import os
from huggingface_hub import login
login(token=os.environ["HF_TOKEN"], add_to_git_credential=False)
PY
fi

# --- 8. Sanity: torch + CUDA + lerobot --------------------------------------
log "Sanity-checking torch / CUDA / lerobot"
python - <<'PY'
import torch
import lerobot
assert torch.cuda.is_available(), "CUDA not visible to torch — driver/runtime mismatch?"
print(f"torch={torch.__version__}  cuda={torch.version.cuda}  "
      f"device={torch.cuda.get_device_name(0)}  lerobot={getattr(lerobot, '__version__', 'unknown')}")
PY

# --- 9. Launch training -----------------------------------------------------
mkdir -p "$OUTPUT_DIR"

log "Launching SmolVLA baseline training"
echo "  job_name        $JOB_NAME"
echo "  dataset.repo_id $DATASET_REPO_ID"
echo "  dataset.root    $DATASET_ROOT"
echo "  steps           $STEPS"
echo "  batch_size      $BATCH_SIZE"
echo "  lr              $LR"
echo "  num_workers     $NUM_WORKERS"
echo "  seed            $SEED"
echo "  output_dir      $OUTPUT_DIR"
echo "  wandb           $WANDB_ENABLE"

train_cmd=(
    lerobot-train
    --policy.path=lerobot/smolvla_base
    --policy.push_to_hub=false
    --policy.device=cuda
    --policy.empty_cameras=2
    --policy.optimizer_lr="$LR"
    --policy.scheduler_warmup_steps=1000
    --policy.scheduler_decay_steps="$STEPS"
    --dataset.repo_id="$DATASET_REPO_ID"
    --dataset.root="$DATASET_ROOT"
    --rename_map='{"observation.images.top":"observation.images.camera1"}'
    --batch_size="$BATCH_SIZE"
    --num_workers="$NUM_WORKERS"
    --steps="$STEPS"
    --seed="$SEED"
    --output_dir="$OUTPUT_DIR"
    --job_name="$JOB_NAME"
    --save_checkpoint=true
    --save_freq=2000
    --log_freq=100
)
if [[ "$WANDB_ENABLE" == "true" ]]; then
    train_cmd+=(--wandb.enable=true)
fi

log "Running: ${train_cmd[*]}"
exec "${train_cmd[@]}"
