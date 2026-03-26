#!/bin/bash
#SBATCH --job-name=scenario_dreamer_ae_waymo
#SBATCH --output=/netscratch/akdogan/projects/scenario-dreamer/outputs/logs/training_%j.log
#SBATCH --error=/netscratch/akdogan/projects/scenario-dreamer/outputs/logs/training_%j.err
#SBATCH --partition=A100-80GB
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00

# Set up environment variables
export SCRATCH_ROOT=/netscratch/akdogan
export HYDRA_SEARCHPATH=file://$(pwd)/cfgs

# Navigate to project directory
cd /netscratch/akdogan/projects/scenario-dreamer

# Run training with appropriate parameters
# For Autoencoder training on Waymo
python3 train.py \
  dataset_name=waymo \
  model_name=autoencoder \
  ae.train.run_name=scenario_dreamer_autoencoder_waymo \
  ae.train.track=False
