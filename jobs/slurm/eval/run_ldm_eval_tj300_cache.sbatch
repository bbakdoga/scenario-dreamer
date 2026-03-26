#!/usr/bin/env bash
#SBATCH --job-name=SD-LDM-EVAL-TJ300
#SBATCH --partition=A100-40GB,A100-80GB,H200-AV,A100-RP,A100-PCI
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

    export AE_RUN_NAME="${AE_RUN_NAME:-scenario_dreamer_autoencoder_sind_control_points_best_2639615}"
    export LDM_RUN_NAME="${LDM_RUN_NAME:-scenario_dreamer_ldm_tianjin300_exp_2640749}"
    export NUM_SAMPLES="${NUM_SAMPLES:-8}"
    export BATCH_SIZE="${BATCH_SIZE:-1}"

    python eval.py dataset_name=sind model_name=ldm \
      "hydra.run.dir=$PROJECT_ROOT/outputs/slurm_logs/ldm_eval_tj300_${SLURM_JOB_ID}" \
      "ldm.eval.run_name=$LDM_RUN_NAME" \
      "ldm.model.autoencoder_run_name=$AE_RUN_NAME" \
      "model@ae.model=sind_autoencoder_experimental" \
      "ae.model.lane_control_point_decoder=true" \
      "ae.model.num_lane_control_points=8" \
      "ae.model.lane_delta_decoder=false" \
      "ae.model.deterministic_latent=true" \
      "ae.model.hidden_dim=768" \
      "ae.model.dim_f=3072" \
      "ae.model.lane_latent_dim=128" \
      "ae.model.agent_latent_dim=16" \
      "ldm.model.lane_latent_dim=128" \
      "ldm.model.agent_latent_dim=16" \
      "ldm.eval.mode=initial_scene" \
      "ldm.eval.num_samples=$NUM_SAMPLES" \
      "ldm.eval.batch_size=$BATCH_SIZE" \
      "ldm.eval.visualize=false" \
      "ldm.eval.cache_samples=true"
  '
