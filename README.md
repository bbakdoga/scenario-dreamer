# Official Repository for Scenario Dreamer

<p align="left">
<a href="https://arxiv.org/abs/2503.22496" alt="arXiv">
    <img src="https://img.shields.io/badge/arXiv-2503.22496-b31b1b.svg?style=flat" /></a>
<a href="https://princeton-computational-imaging.github.io/scenario-dreamer/" alt="webpage">
    <img src="https://img.shields.io/badge/Project Page-Scenario Dreamer-blue" /></a>
<a href="https://youtu.be/kShULuL8VO4" alt="youtube">
    <img src="https://img.shields.io/badge/YouTube-Video-FF0000?logo=youtube&logoColor=FF0000" /></a>
<a href="https://drive.google.com/drive/folders/13DSHf2UhrvguD7i7iYL5SfSDhgLcW_ja?usp=sharing" alt="google drive">
    <img src="https://img.shields.io/badge/Data%20and%20Models-grey?logo=googledrive&logoColor=fff)" /></a>

> [**Scenario Dreamer: Vectorized Latent Diffusion for Generating Driving Simulation Environments**](https://arxiv.org/abs/2503.22496)  
> [Luke Rowe](https://rluke22.github.io)<sup>1,2,6</sup>, [Roger Girgis](https://mila.quebec/en/person/roger-girgis/)<sup>1,3,6</sup>, [Anthony Gosselin](https://www.linkedin.com/in/anthony-gosselin-098b7a1a1/)<sup>1,3</sup>, [Liam Paull](https://liampaull.ca/)<sup>1,2,5</sup>, [Christopher Pal](https://sites.google.com/view/christopher-pal)<sup>1,2,3,5</sup>, [Felix Heide](https://www.cs.princeton.edu/~fheide/)<sup>4,6</sup>  
> <sup>1</sup> Mila, <sup>2</sup> Universite de Montreal, <sup>3</sup> Polytechnique Montreal, <sup>4</sup> Princeton University, <sup>5</sup> CIFAR AI Chair, <sup>6</sup> Torc Robotics

This checkout is currently organized around the **SiND** workflow. The instructions below match the repo's cleaned layout:

- local inputs live under `data/`
- generated artifacts live under `outputs/`
- job wrappers live under `jobs/`
- environment/bootstrap files live under `env/`

## Table of Contents
1. [Setup](#setup)
2. [Repository Layout](#repository-layout)
3. [SiND Data Layout](#sind-data-layout)
4. [Preprocess SiND](#preprocess-sind)
5. [Train the Autoencoder](#train-the-autoencoder)
6. [Cache SiND Latents](#cache-sind-latents)
7. [Train the LDM](#train-the-ldm)
8. [Evaluate and Visualize](#evaluate-and-visualize)
9. [Cluster Jobs](#cluster-jobs)
10. [Citation](#citation)
11. [Acknowledgements](#acknowledgements)

## Setup

Clone the repository and create the environment:

```bash
git clone https://github.com/princeton-computational-imaging/scenario-dreamer.git
cd scenario-dreamer

conda env create -f env/environment.yml
conda activate scenario-dreamer
```

The commands below assume you want a self-contained checkout and keep generated files under `outputs/`. If you prefer another disk, point `SCRATCH_ROOT` there before sourcing the env script.

```bash
export SCRATCH_ROOT="$(pwd)/outputs"
mkdir -p "$SCRATCH_ROOT"
source scripts/define_env_variables.sh
```

Optional W&B setup:

```bash
# simplest local mode
export WANDB_MODE=offline

# or, if you want online logging
# export WANDB_API_KEY=<your_api_key>
# wandb login
```

## Repository Layout

The main folders you will touch for SiND are:

- `data/sind/raw_latest`: local SiND raw recordings
- `data/sind/splits_sind`: train/val/test split files
- `jobs/slurm/preprocess`: preprocessing Slurm jobs
- `jobs/slurm/ae`: autoencoder Slurm jobs
- `jobs/slurm/ldm`: LDM Slurm jobs
- `jobs/slurm/eval`: evaluation and sample caching jobs
- `jobs/shell`: shell helpers for AE training and latent caching
- `outputs/viz`: visualizations
- `outputs/logs`: Slurm stdout/stderr

## SiND Data Layout

The direct commands below expect this input layout:

```text
scenario-dreamer/
  data/
    sind/
      raw_latest/
        Changchun/
        Chongqing/
        Tianjin/
        Xi'an/
      splits_sind/
        train.txt
        val.txt
        test.txt
```

This repo already uses `data/sind/raw_latest` and `data/sind/splits_sind` as the default local SiND locations in the helper scripts.

## Preprocess SiND

The recommended direct entrypoint is the SiND preprocessing module:

```bash
export PROJECT_ROOT="$(pwd)"
export SIND_RAW_LATEST="$PROJECT_ROOT/data/sind/raw_latest"
export SIND_SPLITS_DIR="$PROJECT_ROOT/data/sind/splits_sind"
export SIND_PREPROCESS_DIR="$SCRATCH_ROOT/scenario_dreamer_ae_preprocess_sind"

python -u -m data_processing.sind.preprocess \
  --raw_latest "$SIND_RAW_LATEST" \
  --splits_dir "$SIND_SPLITS_DIR" \
  --out_root "$SIND_PREPROCESS_DIR" \
  --splits train,val,test \
  --parked_to_shoulder \
  --parked_align_heading \
  --agent_rotation auto \
  --agent_flip auto \
  --drop_parked_vehicles
```

This produces the preprocessed pickle cache used by the SiND autoencoder:

```text
$SIND_PREPROCESS_DIR/
  train/
  val/
  test/
```

## Train the Autoencoder

For a direct single-GPU SiND run:

```bash
export AE_RUN_NAME="scenario_dreamer_autoencoder_sind_local"

python train.py dataset_name=sind model_name=autoencoder \
  "ae.train.run_name=$AE_RUN_NAME" \
  "ae.dataset.preprocess=true" \
  "ae.dataset.preprocess_dir=$SIND_PREPROCESS_DIR" \
  "ae.datamodule.train_batch_size=32" \
  "ae.datamodule.val_batch_size=32" \
  "ae.datamodule.num_workers=8" \
  "ae.train.max_steps=2000" \
  "ae.train.track=false"
```

Outputs:

- checkpoints: `$SCRATCH_ROOT/checkpoints/$AE_RUN_NAME`
- train-time visualizations: `outputs/viz/viz_val_$AE_RUN_NAME`

If you want a longer run, increase `ae.train.max_steps` or drop that override and use the config default from `cfgs/train/sind_autoencoder.yaml`.

## Cache SiND Latents

The LDM expects cached AE latents for at least the `train` and `val` splits.

```bash
export LATENT_DIR="$SCRATCH_ROOT/scenario_dreamer_autoencoder_latents_sind"

for SPLIT in train val; do
  python eval.py model_name=autoencoder dataset_name=sind \
    "ae.eval.run_name=$AE_RUN_NAME" \
    "ae.dataset.preprocess_dir=$SIND_PREPROCESS_DIR" \
    "ae.eval.cache_latents.enable_caching=true" \
    "ae.eval.cache_latents.split_name=$SPLIT" \
    "ae.eval.cache_latents.latent_dir=$LATENT_DIR" \
    "ae.eval.num_samples_to_visualize=0"
done
```

This writes cached latents under:

```text
$LATENT_DIR/
  train/
  val/
```

## Train the LDM

Once the AE checkpoint and latent cache exist, train the SiND LDM:

```bash
export LDM_RUN_NAME="scenario_dreamer_ldm_base_sind_local"

python train.py dataset_name=sind model_name=ldm \
  "ldm.model.autoencoder_run_name=$AE_RUN_NAME" \
  "ldm.train.run_name=$LDM_RUN_NAME" \
  "ldm.dataset.dataset_path=$LATENT_DIR" \
  "ldm.datamodule.train_batch_size=16" \
  "ldm.datamodule.val_batch_size=16" \
  "ldm.train.max_steps=2000" \
  "ldm.train.track=false"
```

Outputs:

- checkpoints: `$SCRATCH_ROOT/checkpoints/$LDM_RUN_NAME`
- train-time visualizations: `outputs/viz/viz_val_$LDM_RUN_NAME`

For a full run, remove the short `ldm.train.max_steps=2000` override and use the default schedule from `cfgs/train/sind_ldm.yaml`.

## Evaluate and Visualize

### Autoencoder Reconstructions

```bash
python eval.py dataset_name=sind model_name=autoencoder \
  "ae.eval.run_name=$AE_RUN_NAME" \
  "ae.dataset.preprocess_dir=$SIND_PREPROCESS_DIR"
```

By default this visualizes SiND reconstructions to:

```text
outputs/viz/viz_eval_$AE_RUN_NAME
```

### LDM Initial-Scene Generation

```bash
python eval.py dataset_name=sind model_name=ldm \
  "ldm.eval.run_name=$LDM_RUN_NAME" \
  "ldm.model.autoencoder_run_name=$AE_RUN_NAME" \
  "ldm.dataset.dataset_path=$LATENT_DIR" \
  "ldm.eval.mode=initial_scene" \
  "ldm.eval.num_samples=100" \
  "ldm.eval.visualize=true" \
  "ldm.eval.cache_samples=true"
```

This writes:

- rendered samples: `outputs/viz/viz_gen_samples_$LDM_RUN_NAME`
- cached samples: `$SCRATCH_ROOT/checkpoints/$LDM_RUN_NAME/initial_scene_samples`

### Render City Videos from the Preprocessed SiND Cache

```bash
python scripts/render_sind_city_videos_from_preprocessed.py \
  --preprocess_root "$SIND_PREPROCESS_DIR" \
  --raw_latest "$SIND_RAW_LATEST" \
  --splits_dir "$SIND_SPLITS_DIR" \
  --out_dir "$PROJECT_ROOT/outputs/viz/viz_city_videos"
```

This is useful for quickly checking the preprocessed SiND scenes city by city.

## Cluster Jobs

The repo also contains DFKI-specific Slurm wrappers. They are useful on the current cluster, but the direct Python commands above are the most portable source of truth.

Useful entrypoints:

- preprocess: `jobs/slurm/preprocess/run_sind_preprocess_autoalign_a10040.sbatch`
- AE: `jobs/slurm/ae/run_ae_sind_a10040_workers8_container.sbatch`
- LDM: `jobs/slurm/ldm/run_ldm_sind_rtx3090_short_container.sbatch`
- eval/sample caching: `jobs/slurm/eval/run_ldm_eval_tj300_cache.sbatch`

Examples:

```bash
sbatch --export=ALL,RAW_LATEST="$SIND_RAW_LATEST",SPLITS_DIR="$SIND_SPLITS_DIR",OUT_ROOT="$SIND_PREPROCESS_DIR" \
  jobs/slurm/preprocess/run_sind_preprocess_autoalign_a10040.sbatch
```

```bash
sbatch --export=ALL,SD_RUN_NAME="$AE_RUN_NAME",SD_PREPROCESS_DIR="$SIND_PREPROCESS_DIR" \
  jobs/slurm/ae/run_ae_sind_a10040_workers8_container.sbatch
```

```bash
sbatch --export=ALL,AE_RUN_NAME="$AE_RUN_NAME",LATENT_DIR="$LATENT_DIR" \
  jobs/slurm/ldm/run_ldm_sind_rtx3090_short_container.sbatch
```

## Citation

```bibtex
@InProceedings{rowe2025scenariodreamer,
  title={Scenario Dreamer: Vectorized Latent Diffusion for Generating Driving Simulation Environments},
  author={Rowe, Luke and Girgis, Roger and Gosselin, Anthony and Paull, Liam and Pal, Christopher and Heide, Felix},
  booktitle={Proceedings of the Computer Vision and Pattern Recognition Conference},
  pages={17207--17218},
  year={2025}
}
```

## Acknowledgements

Special thanks to the authors of the following open-source repositories:

- [SLEDGE](https://github.com/autonomousvision/sledge)
- [QCNet](https://github.com/ZikangZhou/QCNet)
- [decision-diffuser](https://github.com/anuragajay/decision-diffuser)
- [latent-diffusion](https://github.com/CompVis/latent-diffusion)
- [ctrl-sim](https://github.com/montrealrobotics/ctrl-sim)
