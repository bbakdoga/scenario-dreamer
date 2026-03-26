#!/usr/bin/env python3

import argparse
import os

import numpy as np
from utils.ae_debug_metrics import compute_lane_metrics


def _lane_lengths(lanes: np.ndarray) -> np.ndarray:
    if lanes.ndim != 3 or lanes.shape[1] < 2:
        return np.zeros((lanes.shape[0],), dtype=np.float64)
    diffs = lanes[:, 1:, :] - lanes[:, :-1, :]
    return np.linalg.norm(diffs, axis=-1).sum(axis=-1)


def _lane_centroids(lanes: np.ndarray) -> np.ndarray:
    return lanes.mean(axis=1)


def _pairwise_lane_l1(gt_lanes: np.ndarray, recon_lanes: np.ndarray) -> np.ndarray:
    gt = gt_lanes[:, None, :, :]
    recon = recon_lanes[None, :, :, :]
    return np.abs(gt - recon).mean(axis=(2, 3))


def _pairwise_centroid_dist(gt_lanes: np.ndarray, recon_lanes: np.ndarray) -> np.ndarray:
    gt_cent = _lane_centroids(gt_lanes)
    recon_cent = _lane_centroids(recon_lanes)
    return np.linalg.norm(gt_cent[:, None, :] - recon_cent[None, :, :], axis=-1)


def _lane_type_labels(lane_types: np.ndarray | None) -> np.ndarray | None:
    if lane_types is None:
        return None
    arr = np.asarray(lane_types)
    if arr.ndim == 2:
        return np.argmax(arr, axis=-1)
    return arr.astype(np.int64)


def _print_global_stats(gt_lanes: np.ndarray, recon_lanes: np.ndarray) -> None:
    gt_cent = _lane_centroids(gt_lanes)
    recon_cent = _lane_centroids(recon_lanes)
    gt_len = _lane_lengths(gt_lanes)
    recon_len = _lane_lengths(recon_lanes)

    print("Counts")
    print(f"  gt_lanes={gt_lanes.shape[0]} recon_lanes={recon_lanes.shape[0]} points_per_lane={gt_lanes.shape[1]}")
    print("Coordinate ranges")
    print(f"  gt_x=[{gt_lanes[..., 0].min():.3f}, {gt_lanes[..., 0].max():.3f}] gt_y=[{gt_lanes[..., 1].min():.3f}, {gt_lanes[..., 1].max():.3f}]")
    print(f"  rc_x=[{recon_lanes[..., 0].min():.3f}, {recon_lanes[..., 0].max():.3f}] rc_y=[{recon_lanes[..., 1].min():.3f}, {recon_lanes[..., 1].max():.3f}]")
    print("Centroid ranges")
    print(f"  gt_centroid_x=[{gt_cent[:, 0].min():.3f}, {gt_cent[:, 0].max():.3f}] gt_centroid_y=[{gt_cent[:, 1].min():.3f}, {gt_cent[:, 1].max():.3f}]")
    print(f"  rc_centroid_x=[{recon_cent[:, 0].min():.3f}, {recon_cent[:, 0].max():.3f}] rc_centroid_y=[{recon_cent[:, 1].min():.3f}, {recon_cent[:, 1].max():.3f}]")
    print("Length stats")
    print(f"  gt_length mean={gt_len.mean():.3f} std={gt_len.std():.3f} min={gt_len.min():.3f} max={gt_len.max():.3f}")
    print(f"  rc_length mean={recon_len.mean():.3f} std={recon_len.std():.3f} min={recon_len.min():.3f} max={recon_len.max():.3f}")


def _print_indexed_stats(
    gt_lanes: np.ndarray,
    recon_lanes: np.ndarray,
    gt_types: np.ndarray | None,
    recon_types: np.ndarray | None,
    top_k: int,
) -> None:
    n = min(gt_lanes.shape[0], recon_lanes.shape[0])
    if n == 0:
        return

    indexed_l1 = np.abs(gt_lanes[:n] - recon_lanes[:n]).mean(axis=(1, 2))
    indexed_centroid = np.linalg.norm(
        _lane_centroids(gt_lanes[:n]) - _lane_centroids(recon_lanes[:n]),
        axis=-1,
    )

    print("\nIndexed lane comparison")
    print(f"  mean_l1={indexed_l1.mean():.3f} median_l1={np.median(indexed_l1):.3f} max_l1={indexed_l1.max():.3f}")
    print(f"  mean_centroid_dist={indexed_centroid.mean():.3f} median_centroid_dist={np.median(indexed_centroid):.3f} max_centroid_dist={indexed_centroid.max():.3f}")

    if gt_types is not None and recon_types is not None:
        type_acc = (gt_types[:n] == recon_types[:n]).mean()
        print(f"  indexed_type_accuracy={type_acc:.3f}")

    worst = np.argsort(indexed_l1)[-top_k:][::-1]
    best = np.argsort(indexed_l1)[:top_k]
    print("  best_index_matches:")
    for i in best:
        print(f"    lane[{i}] l1={indexed_l1[i]:.3f} centroid_dist={indexed_centroid[i]:.3f}")
    print("  worst_index_matches:")
    for i in worst:
        print(f"    lane[{i}] l1={indexed_l1[i]:.3f} centroid_dist={indexed_centroid[i]:.3f}")


def _print_nn_stats(
    gt_lanes: np.ndarray,
    recon_lanes: np.ndarray,
    gt_types: np.ndarray | None,
    recon_types: np.ndarray | None,
    top_k: int,
) -> None:
    if gt_lanes.shape[0] == 0 or recon_lanes.shape[0] == 0:
        return

    pairwise_l1 = _pairwise_lane_l1(gt_lanes, recon_lanes)
    pairwise_cent = _pairwise_centroid_dist(gt_lanes, recon_lanes)
    nn_idx = np.argmin(pairwise_l1, axis=1)
    nn_l1 = pairwise_l1[np.arange(gt_lanes.shape[0]), nn_idx]
    nn_cent = pairwise_cent[np.arange(gt_lanes.shape[0]), nn_idx]

    print("\nNearest-neighbor lane comparison (GT -> Recon)")
    print(f"  mean_nn_l1={nn_l1.mean():.3f} median_nn_l1={np.median(nn_l1):.3f} max_nn_l1={nn_l1.max():.3f}")
    print(f"  mean_nn_centroid_dist={nn_cent.mean():.3f} median_nn_centroid_dist={np.median(nn_cent):.3f} max_nn_centroid_dist={nn_cent.max():.3f}")

    if gt_types is not None and recon_types is not None:
        nn_type_acc = (gt_types == recon_types[nn_idx]).mean()
        print(f"  nn_type_accuracy={nn_type_acc:.3f}")

    best = np.argsort(nn_l1)[:top_k]
    worst = np.argsort(nn_l1)[-top_k:][::-1]
    print("  best_nn_matches:")
    for i in best:
        j = nn_idx[i]
        print(f"    gt[{i}] -> rc[{j}] l1={nn_l1[i]:.3f} centroid_dist={nn_cent[i]:.3f}")
    print("  worst_nn_matches:")
    for i in worst:
        j = nn_idx[i]
        print(f"    gt[{i}] -> rc[{j}] l1={nn_l1[i]:.3f} centroid_dist={nn_cent[i]:.3f}")


def _print_reused_match_stats(gt_lanes: np.ndarray, recon_lanes: np.ndarray) -> None:
    pairwise_l1 = _pairwise_lane_l1(gt_lanes, recon_lanes)
    nn_idx = np.argmin(pairwise_l1, axis=1)
    unique_recon = np.unique(nn_idx)
    print("\nMatching reuse")
    print(f"  unique_recon_matches={unique_recon.size} / recon_lanes={recon_lanes.shape[0]}")
    bincount = np.bincount(nn_idx, minlength=recon_lanes.shape[0])
    reused = np.where(bincount > 1)[0]
    if reused.size == 0:
        print("  no recon lanes reused by multiple GT lanes")
        return
    print("  reused_recon_lanes:")
    for j in reused[:10]:
        print(f"    rc[{j}] matched_by {int(bincount[j])} gt lanes")


def inspect_npz(path: str, top_k: int) -> None:
    data = np.load(path, allow_pickle=True)
    gt_lanes = np.asarray(data["gt_lane_states"], dtype=np.float64)
    recon_lanes = np.asarray(data["recon_lane_states"], dtype=np.float64)
    gt_types = _lane_type_labels(data["gt_lane_types"]) if "gt_lane_types" in data and data["gt_lane_types"] is not None else None
    recon_types = _lane_type_labels(data["recon_lane_types"]) if "recon_lane_types" in data and data["recon_lane_types"] is not None else None
    metrics = compute_lane_metrics(gt_lanes, recon_lanes, gt_types, recon_types)

    print(f"File: {path}")
    _print_global_stats(gt_lanes, recon_lanes)
    _print_indexed_stats(gt_lanes, recon_lanes, gt_types, recon_types, top_k)
    _print_nn_stats(gt_lanes, recon_lanes, gt_types, recon_types, top_k)
    _print_reused_match_stats(gt_lanes, recon_lanes)
    print("\nCompact summary")
    print(f"  lane_indexed_l1_mean={metrics.get('indexed', {}).get('l1', {}).get('mean', 0.0):.3f}")
    print(f"  lane_nn_l1_mean={metrics.get('nearest_neighbor', {}).get('l1', {}).get('mean', 0.0):.3f}")
    print(f"  lane_unique_matches={metrics.get('nearest_neighbor', {}).get('unique_recon_matches', 0)}")
    print(f"  gt_length_mean={metrics.get('lengths', {}).get('gt', {}).get('mean', 0.0):.3f}")
    print(f"  rc_length_mean={metrics.get('lengths', {}).get('recon', {}).get('mean', 0.0):.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Inspect GT/reconstruction lane tensors dumped by debug_ae_gt_vs_recon_batch.py")
    ap.add_argument("npz_path", help="Path to tensors_sample_*.npz")
    ap.add_argument("--top-k", type=int, default=8, help="How many best/worst lanes to print")
    args = ap.parse_args()

    npz_path = os.path.abspath(args.npz_path)
    inspect_npz(npz_path, top_k=args.top_k)


if __name__ == "__main__":
    main()
