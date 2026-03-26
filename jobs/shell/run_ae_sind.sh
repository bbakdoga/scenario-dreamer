#!/usr/bin/env bash
set -euo pipefail

# Go to repo root
cd /netscratch/akdogan/projects/scenario-dreamer || exit 1

# Scratch path expected by scripts/define_env_variables.sh
export SCRATCH_ROOT="/netscratch/akdogan/scenario_dreamer_scratch"
echo "SCRATCH_ROOT=$SCRATCH_ROOT"

export PYTHONPATH="${PYTHONPATH:-}"
source scripts/define_env_variables.sh

# Sanity checks
echo "python: $(which python)"
python -V
python -c "import numpy, torch; print('numpy', numpy.__version__, 'torch', torch.__version__)"

# Weights & Biases: choose ONE approach
export WANDB_MODE=offline
# export WANDB_DISABLED=true

# Add custom py_pkgs to PYTHONPATH (if needed)
export SD_PY_PKGS=/netscratch/akdogan/scenario_dreamer_scratch/py_pkgs_torch22
export PYTHONPATH="$SD_PY_PKGS:${PYTHONPATH:-}"
python -c "import torch, torch_geometric; print('OK', torch.__version__)"

# Make concurrent runs safe by default.
# You can override these via environment variables:
#   SD_RUN_NAME=... SD_NUM_WORKERS=...
RUN_SUFFIX="${SLURM_JOB_ID:-interactive}"
SD_RUN_NAME="${SD_RUN_NAME:-scenario_dreamer_autoencoder_sind_${RUN_SUFFIX}}"

# Multi-worker DataLoader can hang in some Slurm+container setups.
# Default to 0 workers for batch jobs for robustness; override via SD_NUM_WORKERS.
DEFAULT_NUM_WORKERS=8
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  DEFAULT_NUM_WORKERS=0
fi
SD_NUM_WORKERS="${SD_NUM_WORKERS:-$DEFAULT_NUM_WORKERS}"
SD_TRAIN_BS="${SD_TRAIN_BS:-32}"
SD_MAX_STEPS="${SD_MAX_STEPS:-2000}"
SD_LOG_EVERY_N_STEPS="${SD_LOG_EVERY_N_STEPS:-10}"
# Optional: set to an integer (e.g. 200) to checkpoint every N train steps.
SD_CKPT_EVERY_N_TRAIN_STEPS="${SD_CKPT_EVERY_N_TRAIN_STEPS:-}"

# Allow overriding the SiND preprocess directory.
SD_PREPROCESS_DIR="${SD_PREPROCESS_DIR:-$SCRATCH_ROOT/scenario_dreamer_ae_preprocess_sind}"

echo "SD_RUN_NAME=$SD_RUN_NAME"
echo "SD_NUM_WORKERS=$SD_NUM_WORKERS"
echo "SD_TRAIN_BS=$SD_TRAIN_BS"
echo "SD_MAX_STEPS=$SD_MAX_STEPS"
echo "SD_LOG_EVERY_N_STEPS=$SD_LOG_EVERY_N_STEPS"
if [[ -n "${SD_CKPT_EVERY_N_TRAIN_STEPS}" ]]; then
  echo "SD_CKPT_EVERY_N_TRAIN_STEPS=$SD_CKPT_EVERY_N_TRAIN_STEPS"
fi

# Train Autoencoder on SiND
python train.py model_name=autoencoder dataset_name=sind \
  "ae.train.run_name=$SD_RUN_NAME" \
  "ae.train.max_steps=$SD_MAX_STEPS" \
  "ae.train.log_every_n_steps=$SD_LOG_EVERY_N_STEPS" \
  "ae.dataset.preprocess=true" \
  "ae.dataset.preprocess_dir=$SD_PREPROCESS_DIR" \
  "ae.datamodule.train_batch_size=$SD_TRAIN_BS" \
  "ae.datamodule.num_workers=$SD_NUM_WORKERS" \
  ${SD_CKPT_EVERY_N_TRAIN_STEPS:+"ae.train.ckpt_every_n_train_steps=$SD_CKPT_EVERY_N_TRAIN_STEPS"}
