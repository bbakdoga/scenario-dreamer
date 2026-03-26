#!/usr/bin/env bash
#SBATCH --job-name=SD-LDM-SiND-RTX3090-SHORT
#SBATCH --partition=RTX3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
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
    export PROJECT_ROOT=/netscratch/akdogan/projects/scenario-dreamer
    export PYTHONPATH="${PYTHONPATH:-}"
    source scripts/define_env_variables.sh

    # PyG (torch_geometric) isn't in the base container site-packages.
    # We prefer a PyG-only bundle (won't shadow container torch), but if its compiled
    # extensions are ABI-incompatible with the container torch, fall back to a full
    # torch+pyg bundle that is internally consistent.
    if [[ -z "${SD_PY_PKGS:-}" ]]; then
      for candidate in \
        "$SCRATCH_ROOT/py_pkgs_pyg_only" \
        "$SCRATCH_ROOT/py_pkgs_sd_torch220_cu121_pyg253_final" \
        "$SCRATCH_ROOT/py_pkgs_torch220_cu121_pyg253_clean" \
        "$SCRATCH_ROOT/py_pkgs_torch22_pyg"; do
        if [[ -d "$candidate" ]]; then
          export PYTHONPATH="$candidate:${PYTHONPATH:-}"
          if python -c "import torch; import torch_geometric; import torch_cluster" >/dev/null 2>&1; then
            export SD_PY_PKGS="$candidate"
            break
          fi
          # undo for next candidate
          export PYTHONPATH="${PYTHONPATH#${candidate}:}"
        fi
      done
    fi

    if [[ -z "${SD_PY_PKGS:-}" ]]; then
      echo "ERROR: Could not find a working torch_geometric bundle under $SCRATCH_ROOT." >&2
      echo "Tried: py_pkgs_pyg_only, py_pkgs_sd_torch220_cu121_pyg253_final, py_pkgs_torch220_cu121_pyg253_clean, py_pkgs_torch22_pyg" >&2
      exit 3
    fi

    export PYTHONPATH="$SD_PY_PKGS:${PYTHONPATH:-}"
    echo "Using SD_PY_PKGS=$SD_PY_PKGS"

    nvidia-smi

    # Logging
    export WANDB_MODE=offline

    # Required: completed AE run to condition the LDM
    export AE_RUN_NAME="${AE_RUN_NAME:-scenario_dreamer_autoencoder_sind_2513901}"

    # Cache latents for LDM training (train + val)
    export LATENT_DIR="${LATENT_DIR:-$SCRATCH_ROOT/scenario_dreamer_autoencoder_latents_sind}"
    export SD_NUM_WORKERS="${SD_NUM_WORKERS:-8}"

    # If you have a TL-fixed preprocess folder, use it automatically.
    if [[ -d "$SCRATCH_ROOT/scenario_dreamer_ae_preprocess_sind_tlstates" ]]; then
      export SD_PREPROCESS_DIR="$SCRATCH_ROOT/scenario_dreamer_ae_preprocess_sind_tlstates"
    fi

    echo "AE_RUN_NAME=$AE_RUN_NAME"
    echo "LATENT_DIR=$LATENT_DIR"
    echo "SD_PREPROCESS_DIR=${SD_PREPROCESS_DIR:-<default>}"

    export SPLIT_NAME=train
    bash ./jobs/shell/run_cache_latents_sind.sh

    export SPLIT_NAME=val
    bash ./jobs/shell/run_cache_latents_sind.sh

    # Short LDM training
    export LDM_RUN_NAME="${LDM_RUN_NAME:-scenario_dreamer_ldm_short_sind_${SLURM_JOB_ID}}"
    export LDM_MAX_STEPS="${LDM_MAX_STEPS:-2000}"
    export LDM_BATCH_SIZE="${LDM_BATCH_SIZE:-16}"

    echo "LDM_RUN_NAME=$LDM_RUN_NAME"
    echo "LDM_MAX_STEPS=$LDM_MAX_STEPS"
    echo "LDM_BATCH_SIZE=$LDM_BATCH_SIZE"

    mkdir -p "$PROJECT_ROOT/outputs/slurm_logs/ldm_short"

    python train.py dataset_name=sind model_name=ldm \
      "hydra.run.dir=$PROJECT_ROOT/outputs/slurm_logs/ldm_short/${SLURM_JOB_ID}" \
      "ldm.model.autoencoder_run_name=$AE_RUN_NAME" \
      "ldm.train.run_name=$LDM_RUN_NAME" \
      "ldm.train.devices=1" \
      "ldm.train.max_steps=$LDM_MAX_STEPS" \
      "ldm.datamodule.train_batch_size=$LDM_BATCH_SIZE" \
      "ldm.datamodule.val_batch_size=$LDM_BATCH_SIZE" \
      "ldm.train.num_batches_compute_stats=50" \
      "ldm.train.batch_size_compute_stats=256" \
      "ldm.train.track=false"
  '
