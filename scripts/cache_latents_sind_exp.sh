#!/usr/bin/env bash
set -euo pipefail

# Cache AE latents for SiND using the experimental AE (control-point decoder).
# This avoids long Hydra override strings at the CLI and keeps architecture
# consistent with the checkpoint.
#
# Usage:
#   AE_RUN_NAME=... \
#   SD_PREPROCESS_DIR=... \
#   LATENT_DIR=... \
#   SPLIT_NAME=train \
#   SD_NUM_WORKERS=4 \
#   ./scripts/cache_latents_sind_exp.sh

cd /netscratch/akdogan/projects/scenario-dreamer || exit 1

export SCRATCH_ROOT="${SCRATCH_ROOT:-/netscratch/akdogan/scenario_dreamer_scratch}"
source scripts/define_env_variables.sh

export SD_PY_PKGS="${SD_PY_PKGS:-/netscratch/akdogan/scenario_dreamer_scratch/py_pkgs_torch22}"
export PYTHONNOUSERSITE=1
export PYTHONPATH="$SD_PY_PKGS:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$SD_PY_PKGS:$SD_PY_PKGS/torch/lib:${LD_LIBRARY_PATH:-}"

AE_RUN_NAME="${AE_RUN_NAME:-}"
SD_PREPROCESS_DIR="${SD_PREPROCESS_DIR:-}"
LATENT_DIR="${LATENT_DIR:-}"
SPLIT_NAME="${SPLIT_NAME:-train}"
SD_NUM_WORKERS="${SD_NUM_WORKERS:-}"

if [[ -z "$AE_RUN_NAME" ]]; then
  echo "ERROR: AE_RUN_NAME is required." >&2
  exit 2
fi
if [[ -z "$SD_PREPROCESS_DIR" ]]; then
  echo "ERROR: SD_PREPROCESS_DIR is required." >&2
  exit 2
fi
if [[ -z "$LATENT_DIR" ]]; then
  echo "ERROR: LATENT_DIR is required." >&2
  exit 2
fi

mkdir -p "$LATENT_DIR/train" "$LATENT_DIR/val"
mkdir -p /netscratch/akdogan/projects/scenario-dreamer/outputs/slurm_logs/cache_latents_sind_exp

python eval.py model_name=autoencoder dataset_name=sind \
  "hydra.run.dir=/netscratch/akdogan/projects/scenario-dreamer/outputs/slurm_logs/cache_latents_sind_exp" \
  "model@ae.model=sind_autoencoder_experimental" \
  "ae.model.lane_control_point_decoder=true" \
  "ae.model.num_lane_control_points=8" \
  "ae.model.lane_delta_decoder=false" \
  "ae.model.deterministic_latent=true" \
  "ae.eval.run_name=$AE_RUN_NAME" \
  "ae.dataset.preprocess_dir=$SD_PREPROCESS_DIR" \
  "ae.eval.cache_latents.enable_caching=true" \
  "ae.eval.cache_latents.split_name=$SPLIT_NAME" \
  "ae.eval.cache_latents.latent_dir=$LATENT_DIR" \
  "ae.eval.num_samples_to_visualize=0" \
  "ae.model.hidden_dim=768" \
  "ae.model.dim_f=3072" \
  "ae.model.lane_latent_dim=128" \
  "ae.model.agent_latent_dim=16" \
  ${SD_NUM_WORKERS:+"ae.datamodule.num_workers=$SD_NUM_WORKERS"}
