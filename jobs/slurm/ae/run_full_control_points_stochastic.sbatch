#!/usr/bin/env bash
#SBATCH --job-name=full_cp_stochastic
#SBATCH --partition=A100-40GB,A100-80GB,L40S-AV,RTXA6000-AV,RTXA6000,H200-AV,A100-RP,A100-PCI
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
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

    export AE_RUN_NAME="${AE_RUN_NAME:-scenario_dreamer_autoencoder_tianjin_7_28_1_full_control_points_stochastic_${SLURM_JOB_ID}}"
    export SD_PREPROCESS_DIR="${SD_PREPROCESS_DIR:-/netscratch/akdogan/scenario_dreamer_scratch/sind_tianjin_7_28_1_ae_preprocess}"
    export AE_MAX_EPOCHS="${AE_MAX_EPOCHS:-50}"
    export AE_TRAIN_BATCH_SIZE="${AE_TRAIN_BATCH_SIZE:-8}"
    export AE_VAL_BATCH_SIZE="${AE_VAL_BATCH_SIZE:-8}"
    export AE_NUM_WORKERS="${AE_NUM_WORKERS:-4}"
    export AE_KL_WEIGHT="${AE_KL_WEIGHT:-0.001}"

    nvidia-smi
    mkdir -p "$PROJECT_ROOT/outputs/interactive_runs/full_control_points_stochastic"

    python train.py model_name=autoencoder dataset_name=sind \
      "hydra.run.dir=$PROJECT_ROOT/outputs/interactive_runs/full_control_points_stochastic/${SLURM_JOB_ID}" \
      "model@ae.model=sind_autoencoder_experimental" \
      "ae.train.run_name=$AE_RUN_NAME" \
      "ae.dataset.preprocess=true" \
      "ae.dataset.preprocess_dir=$SD_PREPROCESS_DIR" \
      "ae.train.max_epochs=$AE_MAX_EPOCHS" \
      "ae.train.max_steps=1000000000" \
      "ae.model.lane_control_point_decoder=true" \
      "ae.model.num_lane_control_points=8" \
      "ae.model.lane_delta_decoder=false" \
      "ae.model.lane_set_matching=false" \
      "ae.model.lane_only_mode=false" \
      "ae.model.deterministic_latent=false" \
      "ae.model.kl_weight=$AE_KL_WEIGHT" \
      "ae.model.lane_weight=25" \
      "ae.model.lane_anchor_weight=1.0" \
      "ae.model.lane_endpoint_weight=0.5" \
      "ae.model.lane_length_weight=0.25" \
      "ae.model.lane_smoothness_weight=0.5" \
      "ae.model.lane_delta_weight=0.0" \
      "ae.model.lane_conn_weight=20" \
      "ae.model.hidden_dim=768" \
      "ae.model.dim_f=3072" \
      "ae.model.lane_latent_dim=128" \
      "ae.model.agent_latent_dim=16" \
      "ae.datamodule.train_batch_size=$AE_TRAIN_BATCH_SIZE" \
      "ae.datamodule.val_batch_size=$AE_VAL_BATCH_SIZE" \
      "ae.datamodule.num_workers=$AE_NUM_WORKERS" \
      "ae.datamodule.pin_memory=true" \
      "ae.datamodule.persistent_workers=true"
  '
