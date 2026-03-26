#!/usr/bin/env bash
set -euo pipefail

# Go to repo root
cd /netscratch/akdogan/projects/scenario-dreamer || exit 1

# Scratch path expected by scripts/define_env_variables.sh
export SCRATCH_ROOT="/netscratch/akdogan/scenario_dreamer_scratch"
echo "SCRATCH_ROOT=$SCRATCH_ROOT"

export PYTHONPATH="${PYTHONPATH:-}"
source scripts/define_env_variables.sh

# Add custom py_pkgs to PYTHONPATH (if needed)
export SD_PY_PKGS=${SD_PY_PKGS:-/netscratch/akdogan/scenario_dreamer_scratch/py_pkgs_torch22}
export PYTHONPATH="$SD_PY_PKGS:${PYTHONPATH:-}"

# Required: point to the AE run that produced the checkpoint (directory under $SCRATCH_ROOT/checkpoints)
# Example: AE_RUN_NAME=scenario_dreamer_autoencoder_sind_1234567
AE_RUN_NAME=${AE_RUN_NAME:-}
if [[ -z "$AE_RUN_NAME" ]]; then
  echo "ERROR: Set AE_RUN_NAME to your trained autoencoder run directory name."
  echo "Example: AE_RUN_NAME=scenario_dreamer_autoencoder_sind_<SLURM_JOB_ID>"
  exit 2
fi

# Which split to cache
SPLIT_NAME=${SPLIT_NAME:-train}

# Allow overriding the preprocess directory used to locate source files.
SD_PREPROCESS_DIR="${SD_PREPROCESS_DIR:-$SCRATCH_ROOT/scenario_dreamer_ae_preprocess_sind}"

# Optional: override dataloader workers during caching (can speed things up if stable).
SD_NUM_WORKERS="${SD_NUM_WORKERS:-}"

# Where to write cached latents
LATENT_DIR=${LATENT_DIR:-$SCRATCH_ROOT/scenario_dreamer_autoencoder_latents_sind}

echo "AE_RUN_NAME=$AE_RUN_NAME"
echo "SPLIT_NAME=$SPLIT_NAME"
echo "LATENT_DIR=$LATENT_DIR"
echo "SD_PREPROCESS_DIR=$SD_PREPROCESS_DIR"
if [[ -n "$SD_NUM_WORKERS" ]]; then
  echo "SD_NUM_WORKERS=$SD_NUM_WORKERS"
fi

python eval.py model_name=autoencoder dataset_name=sind \
  "ae.eval.run_name=$AE_RUN_NAME" \
  "ae.dataset.preprocess_dir=$SD_PREPROCESS_DIR" \
  "ae.eval.cache_latents.enable_caching=true" \
  "ae.eval.cache_latents.split_name=$SPLIT_NAME" \
  "ae.eval.cache_latents.latent_dir=$LATENT_DIR" \
  "ae.eval.num_samples_to_visualize=0" \
  ${SD_NUM_WORKERS:+"ae.datamodule.num_workers=$SD_NUM_WORKERS"}
