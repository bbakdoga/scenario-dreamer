#!/bin/bash
#SBATCH --job-name=extract-waymo-ae
#SBATCH --partition=L40S-AV
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/netscratch/akdogan/projects/scenario-dreamer/outputs/logs/extract_waymo_ae_%j.out
#SBATCH --error=/netscratch/akdogan/projects/scenario-dreamer/outputs/logs/extract_waymo_ae_%j.err

set -euo pipefail

export PROJECT_ROOT=/netscratch/akdogan/projects/scenario-dreamer
mkdir -p "$PROJECT_ROOT/outputs/logs"
mkdir -p "$PROJECT_ROOT/data"
cd "$PROJECT_ROOT/data"

tar -xf "$PROJECT_ROOT/data/downloads/scenario_dreamer_ae_preprocess_waymo.tar" \
  --no-same-owner --no-same-permissions
