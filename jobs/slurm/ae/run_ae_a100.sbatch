#!/usr/bin/env bash
#SBATCH --job-name=ScenarioDreamer-AE
#SBATCH --partition=A100-80GB
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=/netscratch/akdogan/projects/scenario-dreamer/outputs/logs/%x-%j.out
#SBATCH --error=/netscratch/akdogan/projects/scenario-dreamer/outputs/logs/%x-%j.err

set -euo pipefail

# Run everything INSIDE the container
srun --container-image=/netscratch/akdogan/containers/scenario-dreamer_pytorch_23.12.sqsh \
     --container-workdir=/netscratch/akdogan/projects/scenario-dreamer \
     --container-mounts=/netscratch:/netscratch:rw,/fscratch:/fscratch:ro,/ds:/ds:ro \
     bash -lc '
       set -euo pipefail
       cd /netscratch/akdogan/projects/scenario-dreamer

       mkdir -p outputs/logs
       nvidia-smi

       export SCRATCH_ROOT="/netscratch/akdogan/scenario_dreamer_scratch"
       echo "SCRATCH_ROOT=$SCRATCH_ROOT"

       # Fix for set -u when PYTHONPATH is empty
       export PYTHONPATH="${PYTHONPATH:-}"

       # Repo env vars
       source scripts/define_env_variables.sh

       # Sanity checks (must succeed inside container)
       echo "python: $(which python)"
       python -V
       python -c "import numpy, torch; print(\"numpy\", numpy.__version__, \"torch\", torch.__version__)"

       # Optional: disable wandb
       export WANDB_MODE=offline
       export WANDB_DISABLED=true

       # Train AE
       bash ./jobs/shell/run_ae.sh
     '
