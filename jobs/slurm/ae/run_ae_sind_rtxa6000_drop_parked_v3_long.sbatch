#!/usr/bin/env bash
#SBATCH --job-name=SD-AE-SiND-RTXA6K-LONG
#SBATCH --partition=RTXA6000-AV
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=2-00:00:00
#SBATCH --output=/netscratch/akdogan/projects/scenario-dreamer/outputs/logs/%x-%j.out
#SBATCH --error=/netscratch/akdogan/projects/scenario-dreamer/outputs/logs/%x-%j.err

set -euo pipefail
mkdir -p outputs/logs

# Helps enroot startup on shared systems.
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

    # Long AE run on drop-parked-v3 cache.
    export SD_PREPROCESS_DIR="${SD_PREPROCESS_DIR:-/netscratch/akdogan/scenario_dreamer_scratch/sind_processed_final_drop_parked_v3}"
    export SD_RUN_NAME="${SD_RUN_NAME:-scenario_dreamer_autoencoder_sind_drop_parked_v3_${SLURM_JOB_ID}}"
    export SD_MAX_STEPS="${SD_MAX_STEPS:-30000}"
    export SD_NUM_WORKERS="${SD_NUM_WORKERS:-8}"
    export SD_TRAIN_BS="${SD_TRAIN_BS:-32}"
    export SD_LOG_EVERY_N_STEPS="${SD_LOG_EVERY_N_STEPS:-10}"
    export SD_CKPT_EVERY_N_TRAIN_STEPS="${SD_CKPT_EVERY_N_TRAIN_STEPS:-2000}"

    echo "SD_RUN_NAME=$SD_RUN_NAME"
    echo "SD_PREPROCESS_DIR=$SD_PREPROCESS_DIR"
    echo "SD_MAX_STEPS=$SD_MAX_STEPS"
    echo "SD_TRAIN_BS=$SD_TRAIN_BS"
    echo "SD_NUM_WORKERS=$SD_NUM_WORKERS"
    echo "SD_CKPT_EVERY_N_TRAIN_STEPS=$SD_CKPT_EVERY_N_TRAIN_STEPS"

    bash ./jobs/shell/run_ae_sind.sh
  '
