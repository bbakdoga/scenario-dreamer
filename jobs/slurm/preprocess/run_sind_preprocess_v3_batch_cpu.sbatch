#!/usr/bin/env bash
#SBATCH --job-name=SD-SiND-PRE-V3-CPU
#SBATCH --partition=batch
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00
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
    source scripts/define_env_variables.sh

    export RAW_LATEST="${RAW_LATEST:-/netscratch/akdogan/projects/scenario-dreamer/data/sind/raw_latest}"
    export SPLITS_DIR="${SPLITS_DIR:-/netscratch/akdogan/projects/scenario-dreamer/data/sind/splits_sind}"
    export OUT_ROOT="${OUT_ROOT:-/netscratch/akdogan/scenario_dreamer_scratch/scenario_dreamer_ae_preprocess_sind_v3}"
    export SPLITS="${SPLITS:-train,val,test}"

    echo "RAW_LATEST=$RAW_LATEST"
    echo "SPLITS_DIR=$SPLITS_DIR"
    echo "OUT_ROOT=$OUT_ROOT"
    echo "SPLITS=$SPLITS"
    python --version

    python -u -m data_processing.sind.preprocess \
      --raw_latest "$RAW_LATEST" \
      --splits_dir "$SPLITS_DIR" \
      --out_root "$OUT_ROOT" \
      --splits "$SPLITS" \
      --parked_to_shoulder \
      --parked_align_heading \
      --agent_rotation auto \
      --agent_flip auto \
      --drop_parked_vehicles \
      --include_traffic_lights \
      --synthesize_tl_when_missing
  '
