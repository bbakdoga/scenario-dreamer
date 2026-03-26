#!/usr/bin/env python3

import argparse
import os
import traceback

import torch


def _select_cfg_for_autoencoder(cfg):
    from omegaconf import OmegaConf

    dataset_name = cfg.dataset_name.name
    cfg = cfg.ae
    OmegaConf.set_struct(cfg, False)
    cfg.dataset_name = dataset_name
    OmegaConf.set_struct(cfg, True)
    return cfg


def _viz_unnormalize_cfg(cfg_dataset):
    return {
        'fov': cfg_dataset.fov,
        'min_speed': cfg_dataset.min_speed,
        'max_speed': cfg_dataset.max_speed,
        'min_length': cfg_dataset.min_length,
        'max_length': cfg_dataset.max_length,
        'min_width': cfg_dataset.min_width,
        'max_width': cfg_dataset.max_width,
        'min_lane_x': cfg_dataset.min_lane_x,
        'min_lane_y': cfg_dataset.min_lane_y,
        'max_lane_x': cfg_dataset.max_lane_x,
        'max_lane_y': cfg_dataset.max_lane_y,
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Plot one ground-truth batch directly from the AE dataloader (no reconstruction)."
    )
    ap.add_argument(
        "--overrides",
        nargs="*",
        default=[],
        help="Hydra overrides, e.g. model_name=autoencoder dataset_name=sind ae.dataset.preprocess_dir=/path",
    )
    ap.add_argument("--split", type=str, default="train", choices=["train", "val"])
    ap.add_argument("--num-samples", type=int, default=8, help="How many scenes from the first batch to plot.")
    ap.add_argument(
        "--out-dir",
        type=str,
        required=True,
        help="Directory to save PNGs.",
    )
    ap.add_argument(
        "--adaptive-limits",
        action="store_true",
        help="Use scene extents instead of the fixed [-32, 32] viewport.",
    )
    args = ap.parse_args()

    from cfgs.config import CONFIG_PATH
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    from utils.data_helpers import unnormalize_scene
    from utils.viz import plot_scene

    overrides = list(args.overrides)
    if not any(s.startswith("model_name=") for s in overrides):
        overrides.append("model_name=autoencoder")
    if not any(s.startswith("dataset_name=") for s in overrides):
        overrides.append("dataset_name=sind")
    if not any(s.startswith("ae.datamodule.num_workers=") for s in overrides):
        overrides.append("ae.datamodule.num_workers=0")
    if not any(s.startswith("ae.datamodule.pin_memory=") for s in overrides):
        overrides.append("ae.datamodule.pin_memory=false")
    if not any(s.startswith("ae.datamodule.persistent_workers=") for s in overrides):
        overrides.append("ae.datamodule.persistent_workers=false")

    batch_override = args.num_samples
    if args.split == "train":
        if not any(s.startswith("ae.datamodule.train_batch_size=") for s in overrides):
            overrides.append(f"ae.datamodule.train_batch_size={batch_override}")
    else:
        if not any(s.startswith("ae.datamodule.val_batch_size=") for s in overrides):
            overrides.append(f"ae.datamodule.val_batch_size={batch_override}")

    with initialize_config_dir(config_dir=CONFIG_PATH, version_base=None):
        cfg_root = compose(config_name="config", overrides=overrides)

    cfg = _select_cfg_for_autoencoder(cfg_root)
    datamodule = instantiate(cfg.datamodule, dataset_cfg=cfg.dataset)

    try:
        datamodule.setup("fit")
    except Exception:
        try:
            datamodule.setup(None)
        except Exception:
            pass

    if args.split == "train":
        dl = datamodule.train_dataloader()
    else:
        dl = datamodule.val_dataloader()

    batch = next(iter(dl))

    gt_agent_states = batch['agent'].x.detach().cpu().clone()
    gt_lane_states = batch['lane'].x.detach().cpu().clone()
    gt_agent_types = batch['agent'].type.detach().cpu().numpy()
    gt_lane_types = batch['lane'].type.detach().cpu().numpy() if 'type' in batch['lane'] else None
    agent_batch = batch['agent'].batch.cpu().numpy()
    lane_batch = batch['lane'].batch.cpu().numpy()

    gt_agent_states, gt_lane_states = unnormalize_scene(
        gt_agent_states,
        gt_lane_states,
        **_viz_unnormalize_cfg(cfg.dataset),
    )
    gt_agent_states = gt_agent_states.numpy()
    gt_lane_states = gt_lane_states.numpy()

    os.makedirs(args.out_dir, exist_ok=True)
    num_samples = min(args.num_samples, int(batch.batch_size))
    print(f"Saving {num_samples} GT scenes from split={args.split} to {args.out_dir}")

    for i in range(num_samples):
        scene_i_gt_agents = gt_agent_states[agent_batch == i]
        scene_i_gt_lanes = gt_lane_states[lane_batch == i]
        scene_i_gt_agent_types = gt_agent_types[agent_batch == i]
        scene_i_gt_lane_types = gt_lane_types[lane_batch == i] if gt_lane_types is not None else None

        plot_scene(
            scene_i_gt_agents,
            scene_i_gt_lanes,
            scene_i_gt_agent_types,
            scene_i_gt_lane_types,
            name=f'gt_batch_{args.split}_sample_{i}.png',
            save_dir=args.out_dir,
            adaptive_limits=args.adaptive_limits,
            allow_legacy_tl_segments=False,
        )


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
