#!/usr/bin/env bash
set -euo pipefail

: "${SD_PY_PKGS:?Need SD_PY_PKGS set}"
mkdir -p "$SD_PY_PKGS"

python -m pip install -U pip setuptools wheel --target "$SD_PY_PKGS"

python -m pip install --no-deps --upgrade \
  numpy==1.26.4 scipy==1.11.4 \
  --target "$SD_PY_PKGS"

python -m pip install --no-deps --upgrade \
  --index-url https://download.pytorch.org/whl/cu121 \
  torch==2.2.0+cu121 torchvision==0.17.0+cu121 torchaudio==2.2.0+cu121 \
  --target "$SD_PY_PKGS"

python -m pip install --no-deps --upgrade \
  torch-geometric==2.5.3 \
  --target "$SD_PY_PKGS"

python -m pip install --no-deps --upgrade \
  --find-links https://data.pyg.org/whl/torch-2.2.0+cu121.html \
  pyg-lib torch-scatter torch-sparse torch-cluster torch-spline-conv \
  --target "$SD_PY_PKGS"

python -m pip install --no-deps --upgrade torch-ema==0.3 --target "$SD_PY_PKGS"

python -m pip install --no-deps --upgrade \
  moviepy==2.2.1 decorator==5.2.1 imageio==2.37.2 imageio-ffmpeg==0.6.0 \
  proglog==0.1.12 tqdm==4.67.1 python-dotenv==1.2.1 pillow==11.3.0 \
  --target "$SD_PY_PKGS"

export PYTHONNOUSERSITE=1
export PYTHONPATH="$SD_PY_PKGS:$PYTHONPATH"
export LD_LIBRARY_PATH="$SD_PY_PKGS:$SD_PY_PKGS/torch/lib:$LD_LIBRARY_PATH"

python - <<'PY'
import importlib.util, torch, numpy, os
print("SD_PY_PKGS =", os.environ["SD_PY_PKGS"])
print("torch:", torch.__version__, "from", torch.__file__)
print("numpy:", numpy.__version__, "from", numpy.__file__)
print("torch_geometric spec:", importlib.util.find_spec("torch_geometric"))

import torch_geometric, pyg_lib, torch_scatter, torch_sparse, torch_cluster, torch_spline_conv
print("pyg ok:", torch_geometric.__version__)

from torch_ema import ExponentialMovingAverage
print("torch_ema ok")

import moviepy
print("moviepy ok")
PY
