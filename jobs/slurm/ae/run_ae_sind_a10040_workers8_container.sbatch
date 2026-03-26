#!/usr/bin/env bash
#SBATCH --job-name=SD-AE-SiND-A100
#SBATCH --partition=A100-40GB
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=2-00:00:00
#SBATCH --output=/netscratch/akdogan/projects/scenario-dreamer/outputs/logs/%x-%j.out
#SBATCH --error=/netscratch/akdogan/projects/scenario-dreamer/outputs/logs/%x-%j.err

set -euo pipefail
mkdir -p outputs/logs

# Helps enroot startup on shared systems
export ENROOT_MAX_PROCESSORS=2

srun \
  --container-image=/netscratch/akdogan/containers/scenario-dreamer_pytorch_23.12.sqsh \
  --container-workdir=/netscratch/akdogan/projects/scenario-dreamer \
  --container-mounts=/netscratch:/netscratch:rw,/fscratch:/fscratch:ro,/ds:/ds:ro \
  bash -lc '
    set -euo pipefail
    cd /netscratch/akdogan/projects/scenario-dreamer

    export SCRATCH_ROOT=/netscratch/akdogan/scenario_dreamer_scratch
    export PYTHONPATH="${PYTHONPATH:-}"
    source scripts/define_env_variables.sh

    nvidia-smi

    # Logging
    export WANDB_MODE=offline

    # Train config overrides
    export SD_NUM_WORKERS=8
    export SD_RUN_NAME="${SD_RUN_NAME:-scenario_dreamer_autoencoder_sind_${SLURM_JOB_ID}}"
    export SD_MAX_STEPS="${SD_MAX_STEPS:-10000}"

    # If you have a TL-fixed preprocess folder, use it automatically.
    if [[ -d "$SCRATCH_ROOT/scenario_dreamer_ae_preprocess_sind_tlstates" ]]; then
      export SD_PREPROCESS_DIR="$SCRATCH_ROOT/scenario_dreamer_ae_preprocess_sind_tlstates"
    fi

    echo "SD_RUN_NAME=$SD_RUN_NAME"
    echo "SD_MAX_STEPS=$SD_MAX_STEPS"
    echo "SD_NUM_WORKERS=$SD_NUM_WORKERS"
    echo "SD_PREPROCESS_DIR=${SD_PREPROCESS_DIR:-<default>}"

    bash ./jobs/shell/run_ae_sind.sh

    # Optional: cache AE latents for LDM after training.
    # Enable with: sbatch --export=ALL,CACHE_LATENTS=1 jobs/slurm/ae/run_ae_sind_a10040_workers8_container.sbatch
    if [[ "${CACHE_LATENTS:-0}" == "1" ]]; then
      export AE_RUN_NAME="$SD_RUN_NAME"
      export LATENT_DIR="${LATENT_DIR:-$SCRATCH_ROOT/scenario_dreamer_autoencoder_latents_sind}"
      echo "Caching latents to: $LATENT_DIR"

      export SPLIT_NAME=train
      bash ./jobs/shell/run_cache_latents_sind.sh

      export SPLIT_NAME=val
      bash ./jobs/shell/run_cache_latents_sind.sh
    fi
  '
