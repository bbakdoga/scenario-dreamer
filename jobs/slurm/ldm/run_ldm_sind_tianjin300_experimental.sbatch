#!/usr/bin/env bash
#SBATCH --job-name=SD-LDM-TJ300-EXP
#SBATCH --partition=A100-40GB,A100-80GB,H200-AV,A100-RP,A100-PCI
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=18:00:00
#SBATCH --output=/netscratch/akdogan/projects/scenario-dreamer/outputs/logs/%x-%j.out
#SBATCH --error=/netscratch/akdogan/projects/scenario-dreamer/outputs/logs/%x-%j.err

set -euo pipefail
mkdir -p outputs/logs

export ENROOT_MAX_PROCESSORS=2

srun \
  --container-image=/netscratch/akdogan/containers/scenario-dreamer_pytorch_23.12.sqsh \
  --container-workdir=/netscratch/akdogan/projects/scenario-dreamer \
  --container-mounts=/netscratch:/netscratch:rw,/fscratch:/fscratch:ro,/ds:/ds:ro \
  bash -lc '
    set -euo pipefail
    cd /netscratch/akdogan/projects/scenario-dreamer

    export SCRATCH_ROOT=/netscratch/akdogan/scenario_dreamer_scratch
    export PROJECT_ROOT=/netscratch/akdogan/projects/scenario-dreamer
    source scripts/define_env_variables.sh
    export WANDB_MODE=offline

    export SD_PY_PKGS=/netscratch/akdogan/scenario_dreamer_scratch/py_pkgs_torch22
    export PYTHONNOUSERSITE=1
    export PYTHONPATH="$SD_PY_PKGS:${PYTHONPATH:-}"
    export LD_LIBRARY_PATH="$SD_PY_PKGS:$SD_PY_PKGS/torch/lib:${LD_LIBRARY_PATH:-}"

    export AE_RUN_NAME="${AE_RUN_NAME:-scenario_dreamer_autoencoder_sind_control_points_best_2639615}"
    export SD_PREPROCESS_DIR="${SD_PREPROCESS_DIR:-/netscratch/akdogan/scenario_dreamer_scratch/sind_tianjin_7_28_1_ae_preprocess}"
    export LATENT_DIR="${LATENT_DIR:-/netscratch/akdogan/scenario_dreamer_scratch/scenario_dreamer_autoencoder_latents_sind_tianjin300_exp}"

    export SD_NUM_WORKERS="${SD_NUM_WORKERS:-8}"
    export SPLIT_NAME=train
    bash ./scripts/cache_latents_sind_exp.sh

    export LDM_RUN_NAME="${LDM_RUN_NAME:-scenario_dreamer_ldm_tianjin300_exp_${SLURM_JOB_ID}}"
    export LDM_MAX_STEPS="${LDM_MAX_STEPS:-20000}"
    export LDM_BATCH_SIZE="${LDM_BATCH_SIZE:-8}"

    mkdir -p "$PROJECT_ROOT/outputs/slurm_logs/ldm_tianjin300_exp"

    python train.py dataset_name=sind model_name=ldm \
      "hydra.run.dir=$PROJECT_ROOT/outputs/slurm_logs/ldm_tianjin300_exp/${SLURM_JOB_ID}" \
      "model@ae.model=sind_autoencoder_experimental" \
      "ae.model.lane_control_point_decoder=true" \
      "ae.model.num_lane_control_points=8" \
      "ae.model.lane_delta_decoder=false" \
      "ae.model.deterministic_latent=true" \
      "ae.model.hidden_dim=768" \
      "ae.model.dim_f=3072" \
      "ae.model.lane_latent_dim=128" \
      "ae.model.agent_latent_dim=16" \
      "ldm.model.autoencoder_run_name=$AE_RUN_NAME" \
      "ldm.model.lane_latent_dim=128" \
      "ldm.model.agent_latent_dim=16" \
      "ldm.dataset.dataset_path=$LATENT_DIR" \
      "ldm.train.run_name=$LDM_RUN_NAME" \
      "ldm.train.max_steps=$LDM_MAX_STEPS" \
      "ldm.train.ckpt_every_n_train_steps=2000" \
      "ldm.train.limit_val_batches=0.0" \
      "ldm.train.num_sanity_val_steps=0" \
      "ldm.datamodule.train_batch_size=$LDM_BATCH_SIZE" \
      "ldm.datamodule.val_batch_size=$LDM_BATCH_SIZE" \
      "ldm.train.num_batches_compute_stats=10" \
      "ldm.train.batch_size_compute_stats=64" \
      "ldm.train.track=false"
  '
