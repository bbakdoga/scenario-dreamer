#!/usr/bin/env bash
#SBATCH --job-name=SD-AE-EVAL-CMP
#SBATCH --partition=A100-40GB,A100-80GB,H200-AV,A100-RP,A100-PCI,RTXA6000-AV,RTXA6000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=01:00:00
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

    export AE_RUN_NAME="${AE_RUN_NAME:?AE_RUN_NAME must be set}"
    export SD_PREPROCESS_DIR="${SD_PREPROCESS_DIR:-/netscratch/akdogan/scenario_dreamer_scratch/sind_tianjin_7_28_1_ae_preprocess}"
    export VIZ_DIR="${VIZ_DIR:-$PROJECT_ROOT/outputs/viz/viz_eval_$AE_RUN_NAME}"
    export NUM_SAMPLES="${NUM_SAMPLES:-8}"
    export EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-8}"
    export EVAL_NUM_WORKERS="${EVAL_NUM_WORKERS:-4}"
    export DET_RECON="${DET_RECON:-false}"

    mkdir -p "$VIZ_DIR"

    python eval.py model_name=autoencoder dataset_name=sind \
      "hydra.run.dir=$PROJECT_ROOT/outputs/slurm_logs/ae_eval_compare_${SLURM_JOB_ID}" \
      "model@ae.model=sind_autoencoder_experimental" \
      "ae.eval.run_name=$AE_RUN_NAME" \
      "ae.dataset.preprocess=true" \
      "ae.dataset.preprocess_dir=$SD_PREPROCESS_DIR" \
      "ae.eval.split_name=train" \
      "ae.eval.num_samples_to_visualize=$NUM_SAMPLES" \
      "ae.eval.visualize_lane_graph=false" \
      "ae.eval.viz_dir=$VIZ_DIR" \
      "ae.eval.deterministic_recon=$DET_RECON" \
      "ae.model.lane_control_point_decoder=true" \
      "ae.model.num_lane_control_points=8" \
      "ae.model.lane_delta_decoder=false" \
      "ae.model.hidden_dim=768" \
      "ae.model.dim_f=3072" \
      "ae.model.lane_latent_dim=128" \
      "ae.model.agent_latent_dim=16" \
      "ae.datamodule.val_batch_size=$EVAL_BATCH_SIZE" \
      "ae.datamodule.num_workers=$EVAL_NUM_WORKERS" \
      "ae.datamodule.pin_memory=true" \
      "ae.datamodule.persistent_workers=true"
  '
