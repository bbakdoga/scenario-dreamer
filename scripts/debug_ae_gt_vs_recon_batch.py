#!/usr/bin/env python3

import argparse
import json
import os
import traceback

import matplotlib.pyplot as plt
import numpy as np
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


def _fig_to_rgb_array(fig):
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(h, w, 4)
    return buf[:, :, :3].copy()


def _set_xy_limits(ax, gt_lanes, recon_lanes, gt_agents, recon_agents, pad: float = 5.0):
    pts = []
    for arr in (gt_lanes, recon_lanes):
        if arr is not None and np.asarray(arr).size > 0:
            pts.append(np.asarray(arr)[..., :2].reshape(-1, 2))
    for arr in (gt_agents, recon_agents):
        if arr is not None and np.asarray(arr).size > 0:
            pts.append(np.asarray(arr)[:, :2].reshape(-1, 2))

    if not pts:
        ax.set_xlim(-32, 32)
        ax.set_ylim(-32, 32)
        return

    all_pts = np.concatenate(pts, axis=0)
    finite = np.isfinite(all_pts).all(axis=1)
    all_pts = all_pts[finite]
    if all_pts.size == 0:
        ax.set_xlim(-32, 32)
        ax.set_ylim(-32, 32)
        return

    x_min, y_min = all_pts.min(axis=0)
    x_max, y_max = all_pts.max(axis=0)
    ax.set_xlim(float(x_min - pad), float(x_max + pad))
    ax.set_ylim(float(y_min - pad), float(y_max + pad))


def _plot_lane_overlay(
    ax,
    gt_lanes,
    recon_lanes,
    gt_agents,
    recon_agents,
    lane_metrics,
):
    ax.set_title("Lane Overlay")
    gt_lanes = np.asarray(gt_lanes)
    recon_lanes = np.asarray(recon_lanes)
    for lane in gt_lanes:
        ax.plot(lane[:, 0], lane[:, 1], color="black", alpha=0.45, linewidth=1.0)
    for lane in recon_lanes:
        ax.plot(lane[:, 0], lane[:, 1], color="#d97706", alpha=0.7, linewidth=1.2)

    if gt_agents is not None and np.asarray(gt_agents).size > 0:
        gt_agents = np.asarray(gt_agents)
        ax.scatter(gt_agents[:, 0], gt_agents[:, 1], s=10, c="black", alpha=0.5, label="GT agents")
    if recon_agents is not None and np.asarray(recon_agents).size > 0:
        recon_agents = np.asarray(recon_agents)
        ax.scatter(recon_agents[:, 0], recon_agents[:, 1], s=10, c="#d97706", alpha=0.6, label="Recon agents")

    _set_xy_limits(ax, gt_lanes, recon_lanes, gt_agents, recon_agents)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.15)
    ax.legend(loc="upper right", fontsize=8)

    idx_l1 = lane_metrics.get("indexed", {}).get("l1", {})
    nn_l1 = lane_metrics.get("nearest_neighbor", {}).get("l1", {})
    unique_recon = lane_metrics.get("nearest_neighbor", {}).get("unique_recon_matches", 0)
    ax.text(
        0.02,
        0.02,
        "\n".join(
            [
                f"Indexed L1 mean: {idx_l1.get('mean', 0.0):.3f}",
                f"NN L1 mean: {nn_l1.get('mean', 0.0):.3f}",
                f"Unique matches: {unique_recon}",
            ]
        ),
        transform=ax.transAxes,
        fontsize=8,
        va="bottom",
        ha="left",
        bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"),
    )


def _plot_lane_length_hist(ax, gt_lanes, recon_lanes):
    from utils.ae_debug_metrics import lane_lengths

    gt_lengths = lane_lengths(gt_lanes)
    recon_lengths = lane_lengths(recon_lanes)
    bins = np.linspace(
        0.0,
        max(float(gt_lengths.max()) if gt_lengths.size else 0.0, float(recon_lengths.max()) if recon_lengths.size else 0.0, 1.0),
        20,
    )
    ax.hist(gt_lengths, bins=bins, alpha=0.55, color="black", label="GT")
    ax.hist(recon_lengths, bins=bins, alpha=0.55, color="#d97706", label="Recon")
    ax.set_title("Lane Lengths")
    ax.set_xlabel("Length")
    ax.set_ylabel("Count")
    ax.grid(alpha=0.15)
    ax.legend(fontsize=8)


def _plot_metric_text(ax, lane_metrics, agent_metrics):
    ax.axis("off")
    ax.set_title("Metrics")
    lines = [
        f"Lane idx L1 mean: {lane_metrics.get('indexed', {}).get('l1', {}).get('mean', 0.0):.3f}",
        f"Lane idx centroid mean: {lane_metrics.get('indexed', {}).get('centroid_l2', {}).get('mean', 0.0):.3f}",
        f"Lane NN L1 mean: {lane_metrics.get('nearest_neighbor', {}).get('l1', {}).get('mean', 0.0):.3f}",
        f"Lane NN centroid mean: {lane_metrics.get('nearest_neighbor', {}).get('centroid_l2', {}).get('mean', 0.0):.3f}",
        f"Lane unique matches: {lane_metrics.get('nearest_neighbor', {}).get('unique_recon_matches', 0)}",
        f"GT lane len mean: {lane_metrics.get('lengths', {}).get('gt', {}).get('mean', 0.0):.3f}",
        f"RC lane len mean: {lane_metrics.get('lengths', {}).get('recon', {}).get('mean', 0.0):.3f}",
        f"Agent pos L2 mean: {agent_metrics.get('position_l2', {}).get('mean', 0.0):.3f}",
        f"Agent idx L1 mean: {agent_metrics.get('indexed_l1', {}).get('mean', 0.0):.3f}",
    ]
    ax.text(
        0.02,
        0.98,
        "\n".join(lines),
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        family="monospace",
    )


def _save_diagnostic_figure(
    out_path,
    gt_img,
    recon_img,
    gt_lanes,
    recon_lanes,
    gt_agents,
    recon_agents,
    lane_metrics,
    agent_metrics,
):
    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0], width_ratios=[1.0, 1.0])

    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(gt_img)
    ax0.set_title("GT")
    ax0.axis("off")

    ax1 = fig.add_subplot(gs[0, 1])
    ax1.imshow(recon_img)
    ax1.set_title("Recon")
    ax1.axis("off")

    ax2 = fig.add_subplot(gs[1, 0])
    _plot_lane_overlay(ax2, gt_lanes, recon_lanes, gt_agents, recon_agents, lane_metrics)

    ax3 = fig.add_subplot(gs[1, 1])
    top = ax3.inset_axes([0.0, 0.38, 1.0, 0.62])
    bottom = ax3.inset_axes([0.0, 0.0, 1.0, 0.32])
    _plot_lane_length_hist(top, gt_lanes, recon_lanes)
    _plot_metric_text(bottom, lane_metrics, agent_metrics)
    ax3.axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=250, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


def _load_model_weights(model, run_name: str, save_dir_root: str):
    save_dir = os.path.join(save_dir_root, run_name)
    ckpt_path = os.path.join(save_dir, 'last.ckpt')
    weights_path = os.path.join(save_dir, 'weights.pt')

    if os.path.exists(ckpt_path):
        payload = torch.load(ckpt_path, map_location='cpu')
        state_dict = payload.get('state_dict', payload)
        model.load_state_dict(state_dict)
        return ckpt_path

    if os.path.exists(weights_path):
        payload = torch.load(weights_path, map_location='cpu')
        state_dict = payload.get('state_dict', payload)
        model.load_state_dict(state_dict)
        return weights_path

    raise FileNotFoundError(f"No last.ckpt or weights.pt found under {save_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Debug one AE batch by plotting GT and reconstruction side by side for the same samples."
    )
    ap.add_argument("--overrides", nargs="*", default=[], help="Hydra overrides")
    ap.add_argument("--run-name", required=True, help="Checkpoint run name under ae.train.save_dir / ae.eval.save_dir")
    ap.add_argument("--split", type=str, default="train", choices=["train", "val", "test"])
    ap.add_argument("--num-samples", type=int, default=4)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default=None, help="cpu, cuda, cuda:0. Default: auto")
    ap.add_argument("--deterministic", action="store_true", help="Use posterior mean for recon instead of sampled latents.")
    ap.add_argument("--adaptive-limits", action="store_true")
    ap.add_argument("--dump-tensors", action="store_true", help="Dump normalized tensors for GT/recon as .npz files.")
    args = ap.parse_args()

    from cfgs.config import CONFIG_PATH
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    from torch_geometric.data import Batch
    from utils.ae_debug_metrics import compute_agent_metrics, compute_lane_metrics, metrics_to_json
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

    device = args.device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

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
    elif args.split == "val":
        dl = datamodule.val_dataloader()
    else:
        from models.scenario_dreamer_autoencoder import ScenarioDreamerAutoEncoder
        model = ScenarioDreamerAutoEncoder(cfg)
        dl = model.test_dataloader()

    batch = next(iter(dl))
    batch = batch.to(device)

    from models.scenario_dreamer_autoencoder import ScenarioDreamerAutoEncoder

    model = ScenarioDreamerAutoEncoder(cfg)
    loaded_path = _load_model_weights(model, args.run_name, cfg.train.save_dir)
    model = model.to(device)
    model.eval()

    print(f"Loaded weights from: {loaded_path}")
    print(f"Using device: {device}")

    num_samples = min(args.num_samples, int(batch.batch_size))
    indices = torch.arange(num_samples, device=batch.idx.device)
    subset_data_list = batch.index_select(indices)
    subset_data = Batch.from_data_list(subset_data_list).to(device)

    with torch.no_grad():
        agent_samples, lane_samples, agent_types, lane_types, lane_conn_samples, _ = model._decode_for_viz(
            subset_data,
            deterministic=args.deterministic,
        )

    gt_agent_states = subset_data['agent'].x.detach().cpu().clone()
    gt_lane_states = subset_data['lane'].x.detach().cpu().clone()
    gt_agent_types = subset_data['agent'].type.detach().cpu().numpy()
    gt_lane_types = subset_data['lane'].type.detach().cpu().numpy() if 'type' in subset_data['lane'] else None
    agent_batch = subset_data['agent'].batch.cpu().numpy()
    lane_batch = subset_data['lane'].batch.cpu().numpy()

    gt_agent_states, gt_lane_states = unnormalize_scene(
        gt_agent_states,
        gt_lane_states,
        **_viz_unnormalize_cfg(cfg.dataset),
    )
    gt_agent_states = gt_agent_states.numpy()
    gt_lane_states = gt_lane_states.numpy()

    agent_samples = agent_samples.detach().cpu().numpy()
    lane_samples = lane_samples.detach().cpu().numpy()
    agent_types = agent_types.detach().cpu().numpy()
    lane_types = lane_types.detach().cpu().numpy() if lane_types is not None else None

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"Saving {num_samples} GT/recon comparisons to {args.out_dir}")
    sample_metrics = []

    for i in range(num_samples):
        scene_i_gt_agents = gt_agent_states[agent_batch == i]
        scene_i_gt_lanes = gt_lane_states[lane_batch == i]
        scene_i_gt_agent_types = gt_agent_types[agent_batch == i]
        scene_i_gt_lane_types = gt_lane_types[lane_batch == i] if gt_lane_types is not None else None

        scene_i_agents = agent_samples[agent_batch == i]
        scene_i_lanes = lane_samples[lane_batch == i]
        scene_i_agent_types = agent_types[agent_batch == i]
        scene_i_lane_types = lane_types[lane_batch == i] if lane_types is not None else None

        lane_metrics = compute_lane_metrics(
            scene_i_gt_lanes,
            scene_i_lanes,
            scene_i_gt_lane_types,
            scene_i_lane_types,
        )
        agent_metrics = compute_agent_metrics(
            scene_i_gt_agents,
            scene_i_agents,
        )
        sample_metric = {
            "sample_index": i,
            "lane": lane_metrics,
            "agent": agent_metrics,
        }
        sample_metrics.append(sample_metric)
        metrics_to_json(sample_metric, os.path.join(args.out_dir, f"metrics_sample_{i}.json"))

        gt_fig = plot_scene(
            scene_i_gt_agents,
            scene_i_gt_lanes,
            scene_i_gt_agent_types,
            scene_i_gt_lane_types,
            name=f'gt_sample_{i}.png',
            save_dir=args.out_dir,
            return_fig=True,
            adaptive_limits=args.adaptive_limits,
            allow_legacy_tl_segments=False,
        )
        recon_fig = plot_scene(
            scene_i_agents,
            scene_i_lanes,
            scene_i_agent_types,
            scene_i_lane_types,
            name=f'recon_sample_{i}.png',
            save_dir=args.out_dir,
            return_fig=True,
            adaptive_limits=args.adaptive_limits,
            allow_legacy_tl_segments=False,
        )

        gt_img = _fig_to_rgb_array(gt_fig)
        recon_img = _fig_to_rgb_array(recon_fig)
        plt.close(gt_fig)
        plt.close(recon_fig)

        h = max(gt_img.shape[0], recon_img.shape[0])
        w = gt_img.shape[1] + recon_img.shape[1]
        canvas = np.ones((h, w, 3), dtype=np.uint8) * 255
        canvas[:gt_img.shape[0], :gt_img.shape[1]] = gt_img
        canvas[:recon_img.shape[0], gt_img.shape[1]:gt_img.shape[1] + recon_img.shape[1]] = recon_img

        fig, ax = plt.subplots(figsize=(12, 6))
        ax.imshow(canvas)
        ax.axis('off')
        ax.text(20, 30, "GT", fontsize=16, color='black', bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))
        ax.text(gt_img.shape[1] + 20, 30, "Recon", fontsize=16, color='black', bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))
        fig.savefig(os.path.join(args.out_dir, f'compare_sample_{i}.png'), dpi=300, bbox_inches='tight', pad_inches=0)
        plt.close(fig)

        _save_diagnostic_figure(
            os.path.join(args.out_dir, f"diagnostic_sample_{i}.png"),
            gt_img,
            recon_img,
            scene_i_gt_lanes,
            scene_i_lanes,
            scene_i_gt_agents,
            scene_i_agents,
            lane_metrics,
            agent_metrics,
        )

        if args.dump_tensors:
            np.savez_compressed(
                os.path.join(args.out_dir, f'tensors_sample_{i}.npz'),
                gt_agent_states=scene_i_gt_agents,
                gt_lane_states=scene_i_gt_lanes,
                gt_agent_types=scene_i_gt_agent_types,
                gt_lane_types=scene_i_gt_lane_types,
                recon_agent_states=scene_i_agents,
                recon_lane_states=scene_i_lanes,
                recon_agent_types=scene_i_agent_types,
                recon_lane_types=scene_i_lane_types,
            )

    if sample_metrics:
        summary = {
            "num_samples": len(sample_metrics),
            "lane_indexed_l1_mean": float(np.mean([m["lane"].get("indexed", {}).get("l1", {}).get("mean", 0.0) for m in sample_metrics])),
            "lane_nn_l1_mean": float(np.mean([m["lane"].get("nearest_neighbor", {}).get("l1", {}).get("mean", 0.0) for m in sample_metrics])),
            "lane_unique_matches_mean": float(np.mean([m["lane"].get("nearest_neighbor", {}).get("unique_recon_matches", 0.0) for m in sample_metrics])),
            "lane_recon_length_mean": float(np.mean([m["lane"].get("lengths", {}).get("recon", {}).get("mean", 0.0) for m in sample_metrics])),
            "agent_position_l2_mean": float(np.mean([m["agent"].get("position_l2", {}).get("mean", 0.0) for m in sample_metrics])),
        }
        with open(os.path.join(args.out_dir, "metrics_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, sort_keys=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
