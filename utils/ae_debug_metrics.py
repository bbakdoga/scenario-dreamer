import json
from typing import Any, Dict

import numpy as np


def lane_lengths(lanes: np.ndarray) -> np.ndarray:
    lanes = np.asarray(lanes, dtype=np.float64)
    if lanes.ndim != 3 or lanes.shape[1] < 2:
        return np.zeros((lanes.shape[0],), dtype=np.float64)
    diffs = lanes[:, 1:, :] - lanes[:, :-1, :]
    return np.linalg.norm(diffs, axis=-1).sum(axis=-1)


def lane_centroids(lanes: np.ndarray) -> np.ndarray:
    lanes = np.asarray(lanes, dtype=np.float64)
    if lanes.ndim != 3 or lanes.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.float64)
    return lanes.mean(axis=1)


def pairwise_lane_l1(gt_lanes: np.ndarray, recon_lanes: np.ndarray) -> np.ndarray:
    gt = np.asarray(gt_lanes, dtype=np.float64)[:, None, :, :]
    recon = np.asarray(recon_lanes, dtype=np.float64)[None, :, :, :]
    return np.abs(gt - recon).mean(axis=(2, 3))


def pairwise_centroid_dist(gt_lanes: np.ndarray, recon_lanes: np.ndarray) -> np.ndarray:
    gt_cent = lane_centroids(gt_lanes)
    recon_cent = lane_centroids(recon_lanes)
    return np.linalg.norm(gt_cent[:, None, :] - recon_cent[None, :, :], axis=-1)


def lane_type_labels(lane_types: np.ndarray | None) -> np.ndarray | None:
    if lane_types is None:
        return None
    arr = np.asarray(lane_types)
    if arr.ndim == 2:
        return np.argmax(arr, axis=-1)
    return arr.astype(np.int64)


def _safe_stats(arr: np.ndarray) -> Dict[str, float]:
    arr = np.asarray(arr, dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "median": 0.0, "min": 0.0, "max": 0.0, "std": 0.0}
    return {
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "std": float(arr.std()),
    }


def compute_agent_metrics(gt_agent_states: np.ndarray, recon_agent_states: np.ndarray) -> Dict[str, Any]:
    gt = np.asarray(gt_agent_states, dtype=np.float64)
    recon = np.asarray(recon_agent_states, dtype=np.float64)
    n = min(gt.shape[0], recon.shape[0])
    if n == 0:
        return {"count": 0}

    indexed_l1 = np.abs(gt[:n] - recon[:n]).mean(axis=1)
    pos_l2 = np.linalg.norm(gt[:n, :2] - recon[:n, :2], axis=-1)
    speed_abs = np.abs(gt[:n, 2] - recon[:n, 2]) if gt.shape[1] > 2 and recon.shape[1] > 2 else np.zeros((n,), dtype=np.float64)

    return {
        "count": int(n),
        "indexed_l1": _safe_stats(indexed_l1),
        "position_l2": _safe_stats(pos_l2),
        "speed_abs": _safe_stats(speed_abs),
    }


def compute_lane_metrics(
    gt_lanes: np.ndarray,
    recon_lanes: np.ndarray,
    gt_lane_types: np.ndarray | None = None,
    recon_lane_types: np.ndarray | None = None,
) -> Dict[str, Any]:
    gt_lanes = np.asarray(gt_lanes, dtype=np.float64)
    recon_lanes = np.asarray(recon_lanes, dtype=np.float64)
    gt_types = lane_type_labels(gt_lane_types)
    recon_types = lane_type_labels(recon_lane_types)

    metrics: Dict[str, Any] = {
        "counts": {
            "gt_lanes": int(gt_lanes.shape[0]),
            "recon_lanes": int(recon_lanes.shape[0]),
            "points_per_lane": int(gt_lanes.shape[1]) if gt_lanes.ndim >= 2 else 0,
        },
        "lengths": {
            "gt": _safe_stats(lane_lengths(gt_lanes)),
            "recon": _safe_stats(lane_lengths(recon_lanes)),
        },
    }

    n = min(gt_lanes.shape[0], recon_lanes.shape[0])
    if n > 0:
        indexed_l1 = np.abs(gt_lanes[:n] - recon_lanes[:n]).mean(axis=(1, 2))
        indexed_centroid = np.linalg.norm(
            lane_centroids(gt_lanes[:n]) - lane_centroids(recon_lanes[:n]),
            axis=-1,
        )
        metrics["indexed"] = {
            "count": int(n),
            "l1": _safe_stats(indexed_l1),
            "centroid_l2": _safe_stats(indexed_centroid),
        }
        if gt_types is not None and recon_types is not None:
            metrics["indexed"]["type_accuracy"] = float((gt_types[:n] == recon_types[:n]).mean())

    if gt_lanes.shape[0] > 0 and recon_lanes.shape[0] > 0:
        pairwise_l1 = pairwise_lane_l1(gt_lanes, recon_lanes)
        pairwise_cent = pairwise_centroid_dist(gt_lanes, recon_lanes)
        nn_idx = np.argmin(pairwise_l1, axis=1)
        nn_l1 = pairwise_l1[np.arange(gt_lanes.shape[0]), nn_idx]
        nn_cent = pairwise_cent[np.arange(gt_lanes.shape[0]), nn_idx]
        bincount = np.bincount(nn_idx, minlength=recon_lanes.shape[0])
        metrics["nearest_neighbor"] = {
            "l1": _safe_stats(nn_l1),
            "centroid_l2": _safe_stats(nn_cent),
            "unique_recon_matches": int(np.unique(nn_idx).size),
            "reused_recon_lanes": {
                str(int(j)): int(bincount[j]) for j in np.where(bincount > 1)[0]
            },
        }
        if gt_types is not None and recon_types is not None:
            metrics["nearest_neighbor"]["type_accuracy"] = float((gt_types == recon_types[nn_idx]).mean())

    return metrics


def metrics_to_json(metrics: Dict[str, Any], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, sort_keys=True)
