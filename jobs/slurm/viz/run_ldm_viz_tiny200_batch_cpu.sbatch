#!/usr/bin/env bash
#SBATCH --job-name=SD-LDM-VIZ-TINY200-CPU
#SBATCH --partition=batch
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=00:30:00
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

    export LDM_RUN_NAME="${LDM_RUN_NAME:-scenario_dreamer_ldm_smoke_tiny200_2640376}"
    export SAMPLES_DIR="${SAMPLES_DIR:-/netscratch/akdogan/scenario_dreamer_scratch/checkpoints/$LDM_RUN_NAME/initial_scene_samples}"
    export OUT_DIR="${OUT_DIR:-/netscratch/akdogan/projects/scenario-dreamer/outputs/viz/viz_gen_samples_$LDM_RUN_NAME}"
    export MAX_SAMPLES="${MAX_SAMPLES:-8}"

    python scripts/viz_ldm_samples.py \
      --samples-dir "$SAMPLES_DIR" \
      --out-dir "$OUT_DIR" \
      --max-samples "$MAX_SAMPLES" \
      --adaptive-limits
  '
