#!/usr/bin/env bash
#SBATCH --job-name=full_cp_best
#SBATCH --partition=A100-40GB,A100-80GB,L40S-AV,RTXA6000-AV,RTXA6000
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
    export PYTHONPATH="${PYTHONPATH:-}"
    source scripts/define_env_variables.sh
    export WANDB_MODE=offline

    nvidia-smi

    mkdir -p /netscratch/akdogan/projects/scenario-dreamer/outputs/interactive_runs/full_control_points_best

    python train.py model_name=autoencoder dataset_name=sind \
      model@ae.model=sind_autoencoder_experimental \
      ae.train.run_name=scenario_dreamer_autoencoder_tianjin_7_28_1_full_control_points_best \
      ae.dataset.preprocess=true \
      ae.dataset.preprocess_dir=/netscratch/akdogan/scenario_dreamer_scratch/sind_tianjin_7_28_1_ae_preprocess \
      ae.train.max_epochs=50 \
      ae.train.max_steps=1000000000 \
      ae.model.lane_control_point_decoder=true \
      ae.model.num_lane_control_points=8 \
      ae.model.lane_delta_decoder=false \
      ae.model.lane_set_matching=false \
      ae.model.lane_only_mode=false \
      ae.model.deterministic_latent=true \
      ae.model.kl_weight=0.0 \
      ae.model.lane_weight=25 \
      ae.model.lane_anchor_weight=1.0 \
      ae.model.lane_endpoint_weight=0.5 \
      ae.model.lane_length_weight=0.25 \
      ae.model.lane_smoothness_weight=0.5 \
      ae.model.lane_delta_weight=0.0 \
      ae.model.lane_conn_weight=20 \
      ae.model.hidden_dim=768 \
      ae.model.dim_f=3072 \
      ae.model.lane_latent_dim=128 \
      ae.model.agent_latent_dim=16 \
      ae.datamodule.train_batch_size=8 \
      ae.datamodule.val_batch_size=8 \
      ae.datamodule.num_workers=4 \
      ae.datamodule.pin_memory=true \
      ae.datamodule.persistent_workers=true \
      hydra.run.dir=/netscratch/akdogan/projects/scenario-dreamer/outputs/interactive_runs/full_control_points_best
  '
