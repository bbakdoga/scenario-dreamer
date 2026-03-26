#!/usr/bin/env bash
set -euo pipefail

############################################
# Config you may change
############################################
PARTITION="${PARTITION:-L40S}"             # e.g. L40S or A100-40GB
GPUS="${GPUS:-1}"
CPUS="${CPUS:-8}"
MEM="${MEM:-96G}"
TIME="${TIME:-00:45:00}"
IMMEDIATE="${IMMEDIATE:-300}"

CONTAINER_IMAGE="${CONTAINER_IMAGE:-/netscratch/akdogan/containers/scenario-dreamer_pytorch_23.12.sqsh}"
CONTAINER_WORKDIR="${CONTAINER_WORKDIR:-/netscratch/akdogan/projects/scenario-dreamer}"
CONTAINER_MOUNTS="${CONTAINER_MOUNTS:-/netscratch:/netscratch:rw,/fscratch:/fscratch:ro,/ds:/ds:ro}"

# Where to install Python packages (MUST be on a writeable filesystem)
SD_PY_PKGS="${SD_PY_PKGS:-/netscratch/$USER/scenario_dreamer_scratch/py_pkgs_torch220_cu121_pyg253_clean}"

############################################
# Host-side prep (important for pyxis/enroot)
############################################
export ENROOT_MAX_PROCESSORS="${ENROOT_MAX_PROCESSORS:-1}"

echo "==> Using SD_PY_PKGS=$SD_PY_PKGS"
echo "==> Using ENROOT_MAX_PROCESSORS=$ENROOT_MAX_PROCESSORS"
echo "==> Partition=$PARTITION GPU=$GPUS CPU=$CPUS MEM=$MEM TIME=$TIME"

# Start fresh (optional but recommended)
rm -rf "$SD_PY_PKGS"
mkdir -p "$SD_PY_PKGS"

############################################
# Run the container job that installs deps
############################################
srun --partition="$PARTITION" --gpus="$GPUS" --cpus-per-task="$CPUS" --mem="$MEM" \
  --time="$TIME" --immediate="$IMMEDIATE" \
  --container-image="$CONTAINER_IMAGE" \
  --container-workdir="$CONTAINER_WORKDIR" \
  --container-mounts="$CONTAINER_MOUNTS" \
  --export=ALL,ENROOT_MAX_PROCESSORS,SD_PY_PKGS \
  bash -lc '
    set -euo pipefail

    echo "==> Python:" $(which python)
    python -V

    echo "==> Upgrading pip tooling into target dir"
    python -m pip install -U pip setuptools wheel --target "$SD_PY_PKGS"

    echo "==> Pin numpy/scipy (NO-DEPS to prevent upgrades)"
    python -m pip install --no-deps --upgrade numpy==1.26.4 scipy==1.11.4 --target "$SD_PY_PKGS"

    echo "==> Install torch stack (NO-DEPS, pinned cu121)"
    python -m pip install --no-deps --upgrade \
      --index-url https://download.pytorch.org/whl/cu121 \
      torch==2.2.0+cu121 torchvision==0.17.0+cu121 torchaudio==2.2.0+cu121 \
      --target "$SD_PY_PKGS"

    echo "==> Install torch-geometric (NO-DEPS)"
    python -m pip install --no-deps --upgrade torch-geometric==2.5.3 --target "$SD_PY_PKGS"

    echo "==> Install PyG CUDA extension wheels for torch 2.2.0+cu121 (NO-DEPS)"
    python -m pip install --no-deps --upgrade \
      --find-links https://data.pyg.org/whl/torch-2.2.0+cu121.html \
      pyg-lib torch-scatter torch-sparse torch-cluster torch-spline-conv \
      --target "$SD_PY_PKGS"

    echo "==> Extras (NO-DEPS so they do NOT pull torch/numpy upgrades)"
    python -m pip install --no-deps --upgrade torch-ema --target "$SD_PY_PKGS"

    # moviepy pulls numpy>=1.25 normally, so we install its runtime deps ourselves (NO-DEPS)
    echo "==> moviepy + runtime deps (ALL NO-DEPS to prevent numpy 2.x)"
    python -m pip install --no-deps --upgrade \
      moviepy==2.2.1 decorator imageio imageio-ffmpeg proglog python-dotenv pillow tqdm \
      --target "$SD_PY_PKGS"

    # Re-pin at the end to guarantee nothing drifted
    echo "==> Re-pin numpy/scipy again (safety)"
    python -m pip install --no-deps --upgrade numpy==1.26.4 scipy==1.11.4 --target "$SD_PY_PKGS"

    echo "==> Sanity check imports"
    export PYTHONNOUSERSITE=1
    export PYTHONPATH="$SD_PY_PKGS:$PYTHONPATH"
    export LD_LIBRARY_PATH="$SD_PY_PKGS:$SD_PY_PKGS/torch/lib:$LD_LIBRARY_PATH"

    python - <<'"'"'PY'"'"'
import numpy, torch
print("numpy:", numpy.__version__)
print("torch:", torch.__version__, "cuda:", torch.version.cuda, "cuda_available:", torch.cuda.is_available())
assert numpy.__version__.startswith("1.26."), numpy.__version__
assert torch.__version__.startswith("2.2.0"), torch.__version__

import pyg_lib, torch_scatter, torch_sparse, torch_cluster, torch_spline_conv
print("pyg extensions: OK")

from torch_ema import ExponentialMovingAverage
print("torch_ema: OK")

import moviepy
print("moviepy: OK")

import torch_geometric
print("torch_geometric:", torch_geometric.__version__)
PY

    echo "==> DONE: environment built in $SD_PY_PKGS"
  '
