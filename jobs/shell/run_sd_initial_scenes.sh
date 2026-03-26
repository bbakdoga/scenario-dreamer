#!/bin/bash
set -e

# Make PROJECT_ROOT and SCRATCH_ROOT real *environment* variables
export PROJECT_ROOT=/netscratch/akdogan/projects/scenario-dreamer
export SCRATCH_ROOT=/netscratch/akdogan/scenario-dreamer

cd "$PROJECT_ROOT"

srun -K \
  --job-name="sd_initial_scenes" \
  --gpus=1 \
  --mem-per-gpu=64G \
  --cpus-per-task=8 \
  --container-image=/enroot/nvcr.io_nvidia_pytorch_23.12-py3.sqsh \
  --container-mounts=/netscratch/akdogan:/netscratch/akdogan \
  --container-workdir="$PROJECT_ROOT" \
  bash -lc '
    # Re-export inside the container (Hydra env resolver looks here)
    export PROJECT_ROOT=/netscratch/akdogan/projects/scenario-dreamer
    export SCRATCH_ROOT=/netscratch/akdogan/scenario_dreamer_scratch

    export PIP_TARGET=/netscratch/akdogan/pip-packages
    export PYTHONPATH="$PIP_TARGET:$PYTHONPATH"

    echo "Checking if hydra is already installed (in PIP_TARGET=$PIP_TARGET)..."
    python -c "import hydra" 2>/dev/null || {
      echo "hydra not found, installing dependencies into $PIP_TARGET ..."
      mkdir -p "$PIP_TARGET"

      # deps without pulling in random new torch/numpy
      pip install --target "$PIP_TARGET" --no-deps \
        antlr4-python3-runtime==4.9.3 \
        omegaconf==2.3.0 \
        hydra-core==1.3.2 \
        moviepy==1.0.3 \
        wandb==0.18.5 \
        tqdm==4.66.5 \
        lightning-utilities==0.15.2 \
        torch-ema==0.3 \
        torch-geometric==2.6.1 \
        pytorch-lightning==2.4.0

      echo "Finished installing dependencies."
    }

    # Make sure the parent dir for Hydra runs exists
    mkdir -p /netscratch/akdogan/projects/scenario-dreamer/outputs/hydra_runs

    echo "Starting Scenario Dreamer eval..."
    python eval.py \
     hydra.run.dir=/netscratch/akdogan/projects/scenario-dreamer/outputs/hydra_runs \
     dataset_name=waymo \
     model_name=ldm \
     ldm.eval.mode=initial_scene \
     ldm.model.num_l2l_blocks=3 \
     ldm.eval.run_name=scenario_dreamer_ldm_large_waymo \
     ldm.model.autoencoder_run_name=scenario_dreamer_autoencoder_waymo \
     ldm.eval.num_samples=10 \
     ldm.eval.visualize=True \
     # hydra.run.dir=/netscratch/akdogan/projects/scenario-dreamer/outputs/hydra_runs \
     # dataset_name=waymo \
     # model_name=ldm \
     # ldm.eval.mode=initial_scene \
    #  ldm.model.num_l2l_blocks=3 \
   #   ldm.eval.run_name=scenario_dreamer_ldm_large_waymo \
  #    ldm.model.autoencoder_run_name=scenario_dreamer_autoencoder_waymo \
 #     ldm.eval.num_samples=10 \
#      ldm.eval.visualize=True
  '
