#!/usr/bin/env python3

import argparse
import os
import pickle

try:
    import numpy as np
except ModuleNotFoundError as e:
    raise SystemExit(
        "Missing dependency 'numpy'. Activate your ScenarioDreamer environment or install deps, e.g. `pip install numpy matplotlib`."
    ) from e

try:
    from utils.viz import plot_scene
except ModuleNotFoundError as e:
    raise SystemExit(
        "Missing visualization dependencies (likely 'matplotlib'). Activate your ScenarioDreamer environment or install deps, e.g. `pip install matplotlib`."
    ) from e


def _as_labels(x):
    if x is None:
        return None
    arr = np.asarray(x)
    if arr.ndim == 2:
        return np.argmax(arr, axis=-1)
    return arr


def _agent_states_for_plot(agent_states: np.ndarray) -> np.ndarray:
    """Convert various agent-state layouts into the format expected by plot_scene.

    plot_scene expects at least:
      [x, y, speed, cos(heading), sin(heading), length, width]

    SiND/Waymo-style caches are often:
      [x, y, vx, vy, heading, length, width, existence]
    """
    agent_states = np.asarray(agent_states)
    if agent_states.ndim != 2 or agent_states.shape[1] < 7:
        raise ValueError(f"Unexpected agent_states shape: {agent_states.shape}")

    # Heuristic: if cols 3/4 look like cos/sin already, keep them.
    if agent_states.shape[1] >= 7:
        c3 = agent_states[:, 3]
        c4 = agent_states[:, 4]
        if np.all(np.isfinite(c3)) and np.all(np.isfinite(c4)) and np.max(np.abs(c3)) <= 1.2 and np.max(np.abs(c4)) <= 1.2:
            # assume already [x,y,speed,cos,sin,length,width,(...)]
            return agent_states[:, :7].astype(np.float64)

    # Otherwise assume [x,y,vx,vy,heading,length,width,(exist)]
    if agent_states.shape[1] < 7:
        raise ValueError(f"Need at least 7 dims to convert, got: {agent_states.shape[1]}")

    x = agent_states[:, 0]
    y = agent_states[:, 1]
    vx = agent_states[:, 2]
    vy = agent_states[:, 3]
    heading = agent_states[:, 4]
    length = agent_states[:, 5]
    width = agent_states[:, 6]

    speed = np.sqrt(vx ** 2 + vy ** 2)
    cos_h = np.cos(heading)
    sin_h = np.sin(heading)

    out = np.stack([x, y, speed, cos_h, sin_h, length, width], axis=-1)
    return out.astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True, help="Path to a SiND scenario_dreamer .pkl produced by preprocess_sind_dataset.py")
    ap.add_argument("--out_dir", default="debug_plots", help="Directory to write PNG")
    ap.add_argument("--name", default=None, help="Output filename (default: derived from pkl basename)")
    ap.add_argument("--adaptive_limits", action="store_true", help="Use occupancy tiles for limits if present (usually not for SiND pkls)")
    args = ap.parse_args()

    with open(args.pkl, "rb") as f:
        d = pickle.load(f)

    road_points = np.asarray(d.get("road_points"))
    lane_types = d.get("lane_types", None)

    agent_states = np.asarray(d.get("agent_states"))
    agent_types = d.get("agent_types", None)

    if road_points is None or road_points.size == 0:
        raise ValueError("road_points missing/empty")
    if agent_states is None or agent_states.size == 0:
        raise ValueError("agent_states missing/empty")

    agent_type_labels = _as_labels(agent_types)
    if agent_type_labels is None:
        # fall back to all-vehicle
        agent_type_labels = np.zeros((agent_states.shape[0],), dtype=np.int64)

    # Map SiND types to viz palette if needed.
    # plot_scene expects: 0 vehicles, 1 pedestrians, 2 immobile/static
    # If your agent types are [vehicle, pedestrian, static], argmax already matches.

    agent_states_plot = _agent_states_for_plot(agent_states)

    os.makedirs(args.out_dir, exist_ok=True)
    out_name = args.name
    if out_name is None:
        base = os.path.basename(args.pkl)
        out_name = os.path.splitext(base)[0] + ".png"

    plot_scene(
        agent_states=agent_states_plot,
        road_points=road_points,
        agent_types=agent_type_labels,
        lane_types=lane_types,
        name=out_name,
        save_dir=args.out_dir,
        return_fig=False,
        adaptive_limits=bool(args.adaptive_limits),
        route=None,
    )

    print("Wrote:", os.path.join(args.out_dir, out_name))


if __name__ == "__main__":
    main()
