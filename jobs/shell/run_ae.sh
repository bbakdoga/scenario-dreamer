#!/usr/bin/env bash
set -euo pipefail

# Go to repo root
cd /netscratch/akdogan/projects/scenario-dreamer || exit 1

# Scratch path expected by scripts/define_env_variables.sh
export SCRATCH_ROOT="/netscratch/akdogan/scenario_dreamer_scratch"
echo "SCRATCH_ROOT=$SCRATCH_ROOT"

# OPTIONAL: if you have to enter the correct environment/container, do it here
# Example patterns (uncomment the one you actually use):
# source ./env/interactive.sh
# source /path/to/venv/bin/activate
# conda activate scenario-dreamer

export PYTHONPATH="${PYTHONPATH:-}"
# Load repo env vars (uses SCRATCH_ROOT)
source scripts/define_env_variables.sh

# Sanity checks: confirm we're using the right python and key libs
echo "python: $(which python)"
python -V
python -c "import numpy, torch; print('numpy', numpy.__version__, 'torch', torch.__version__)"

# Weights & Biases: choose ONE approach
export WANDB_MODE=offline        # logs locally, no internet needed
# export WANDB_DISABLED=true     # uncomment instead if you want to fully disable wandb

# Add custom py_pkgs to PYTHONPATH (if needed)
export SD_PY_PKGS=/netscratch/akdogan/scenario_dreamer_scratch/py_pkgs_torch22
export PYTHONPATH="$SD_PY_PKGS:${PYTHONPATH:-}"
# Additional sanity check for torch_geometric
python -c "import torch, torch_geometric; from torch_geometric.loader import DataLoader; print('OK', torch.__version__, torch_geometric.__version__)"

# Allow quick runs by default; override via environment variables.
RUN_SUFFIX="${SLURM_JOB_ID:-interactive}"
SD_RUN_NAME="${SD_RUN_NAME:-scenario_dreamer_autoencoder_waymo_${RUN_SUFFIX}}"
SD_MAX_STEPS="${SD_MAX_STEPS:-2000}"
SD_LOG_EVERY_N_STEPS="${SD_LOG_EVERY_N_STEPS:-10}"

echo "SD_RUN_NAME=$SD_RUN_NAME"
echo "SD_MAX_STEPS=$SD_MAX_STEPS"
echo "SD_LOG_EVERY_N_STEPS=$SD_LOG_EVERY_N_STEPS"

# Train Autoencoder on Waymo dataset with preprocessing
python train.py model_name=autoencoder dataset_name=waymo \
  "ae.train.run_name=$SD_RUN_NAME" \
  "ae.train.max_steps=$SD_MAX_STEPS" \
  "ae.train.log_every_n_steps=$SD_LOG_EVERY_N_STEPS" \
  "ae.dataset.preprocess=true" \
  "ae.dataset.preprocess_dir=$SCRATCH_ROOT/scenario_dreamer_ae_preprocess_waymo" \
  "ae.datamodule.num_workers=2"
