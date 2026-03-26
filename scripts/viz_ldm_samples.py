#!/usr/bin/env python3
import argparse
import os
import pickle
from typing import Optional

import numpy as np

from utils.viz import plot_scene


def _load_sample(path: str) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


def _safe_get(d: dict, key: str) -> Optional[np.ndarray]:
    return d.get(key, None) if isinstance(d, dict) else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples-dir", required=True, help="Directory with cached LDM sample .pkl files")
    ap.add_argument("--out-dir", required=True, help="Directory to write PNGs")
    ap.add_argument("--max-samples", type=int, default=32, help="Max samples to visualize")
    ap.add_argument("--adaptive-limits", action="store_true", help="Use adaptive plot limits")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    files = sorted([f for f in os.listdir(args.samples_dir) if f.endswith(".pkl")])
    if not files:
        raise FileNotFoundError(f"No .pkl files found in {args.samples_dir}")

    n = min(args.max_samples, len(files))
    print(f"Visualizing {n} samples from {args.samples_dir} -> {args.out_dir}")

    for i, fname in enumerate(files[:n]):
        path = os.path.join(args.samples_dir, fname)
        data = _load_sample(path)
        agent_states = _safe_get(data, "agent_states")
        road_points = _safe_get(data, "road_points")
        agent_types = _safe_get(data, "agent_types")
        lane_types = _safe_get(data, "lane_types")

        plot_scene(
            agent_states=agent_states,
            road_points=road_points,
            agent_types=agent_types,
            lane_types=lane_types,
            name=f"ldm_sample_{i:03d}",
            save_dir=args.out_dir,
            return_fig=False,
            adaptive_limits=args.adaptive_limits,
        )


if __name__ == "__main__":
    main()
