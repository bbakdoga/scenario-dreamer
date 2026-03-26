import argparse
from pathlib import Path
from typing import Optional, Tuple
import math
import numpy as np
import pandas as pd

# --- 1. LOCAL HELPERS & UPDATED TRANSFORM FUNCTION ---

def _snap_vehicle_agents_to_lanes(
    agent_states: np.ndarray,
    agent_type_labels: np.ndarray,
    road_points: np.ndarray,
    *,
    mode: str,
    max_dist_m: float,
) -> np.ndarray:
    """Snap vehicle agents to nearest lane centerline (debug/visualization aid)."""
    mode = str(mode).lower()
    if mode == "none" or agent_states.size == 0 or road_points.size == 0:
        return agent_states

    if road_points.ndim != 3 or road_points.shape[-1] != 2 or road_points.shape[1] < 2:
        return agent_states

    seg_a = road_points[:, :-1, :].reshape(-1, 2).astype(np.float64, copy=False)
    seg_b = road_points[:, 1:, :].reshape(-1, 2).astype(np.float64, copy=False)
    seg_ab = seg_b - seg_a
    seg_ab2 = np.sum(seg_ab * seg_ab, axis=1)
    seg_ab2 = np.maximum(seg_ab2, 1e-12)

    out = agent_states.copy()
    max_d2 = float(max_dist_m) ** 2

    for i in range(out.shape[0]):
        if int(agent_type_labels[i]) != 0:
            continue

        p = out[i, :2].astype(np.float64, copy=False)
        ap = p[None, :] - seg_a
        t = np.sum(ap * seg_ab, axis=1) / seg_ab2
        t = np.clip(t, 0.0, 1.0)
        proj = seg_a + seg_ab * t[:, None]
        d = proj - p[None, :]
        d2 = np.sum(d * d, axis=1)
        j = int(np.argmin(d2))
        if float(d2[j]) > max_d2:
            continue

        lane_dir = seg_ab[j]
        n = float(np.linalg.norm(lane_dir))
        if n < 1e-9:
            continue
        lane_dir = lane_dir / n

        if mode in {"xy", "both"}:
            out[i, 0] = float(proj[j, 0])
            out[i, 1] = float(proj[j, 1])

        if mode in {"heading", "both"}:
            h = out[i, 3:5]
            hn = float(np.linalg.norm(h))
            if hn > 1e-6:
                h = h / hn
                if float(np.dot(h, lane_dir)) < 0.0:
                    lane_dir = -lane_dir
            out[i, 3] = float(lane_dir[0])
            out[i, 4] = float(lane_dir[1])

    return out

# --- UPDATED TRANSFORM FUNCTION (The Key Fix) ---
def _estimate_agent_transform(
    agent_xy: np.ndarray,
    road_points: np.ndarray,
    candidate_degs=(0, 90, 180, 270),
    candidate_flips=((False, False), (True, False), (False, True), (True, True)),
    max_agents: int = 2000,
    max_lane_points: int = 6000,
    min_improve_m: float = 0.5,
    search_radius_m: float = 50.0,  # 50m radius to catch large offsets
    step_size_m: float = 2.0
) -> Tuple[float, bool, bool, float, float]:
    
    if agent_xy is None or agent_xy.size == 0:
        return 0.0, False, False, 0.0, 0.0
    if road_points is None or np.asarray(road_points).size == 0:
        return 0.0, False, False, 0.0, 0.0

    rp = np.asarray(road_points, dtype=np.float64).reshape(-1, 2)
    rp = rp[np.isfinite(rp).all(axis=1)]
    if rp.size > max_lane_points:
        idx = np.linspace(0, rp.shape[0] - 1, int(max_lane_points), dtype=np.int64)
        rp = rp[idx]

    xy = np.asarray(agent_xy, dtype=np.float64).reshape(-1, 2)
    xy = xy[np.isfinite(xy).all(axis=1)]
    if xy.size > max_agents:
        idx = np.linspace(0, xy.shape[0] - 1, int(max_agents), dtype=np.int64)
        xy = xy[idx]

    def _median_min_dist(xy_t: np.ndarray) -> float:
        chunk = 512
        mins = []
        for i in range(0, xy_t.shape[0], chunk):
            a = xy_t[i:i + chunk]
            diff = a[:, None, :] - rp[None, :, :]
            d2 = np.sum(diff * diff, axis=-1)
            mins.append(np.sqrt(np.min(d2, axis=1)))
        return float(np.median(np.concatenate(mins, axis=0)))

    best = (float("inf"), 0.0, False, False, 0.0, 0.0) # score, deg, flip_x, flip_y, dx, dy
    
    # Grid Search: Rotation -> Flip -> Translation
    grid_vals = np.arange(-search_radius_m, search_radius_m + 0.1, step_size_m)
    
    print(f"[INFO] Auto-aligning... (Radius={search_radius_m}m)")

    for deg in candidate_degs:
        rad = math.radians(float(deg))
        c, s = math.cos(rad), math.sin(rad)
        rot = np.array([[c, -s], [s, c]], dtype=np.float64)
        
        for flip_x, flip_y in candidate_flips:
            base_xy = xy.copy()
            if flip_x: base_xy[:, 0] *= -1.0
            if flip_y: base_xy[:, 1] *= -1.0
            if deg != 0: base_xy = base_xy @ rot.T
            
            for dx in grid_vals:
                for dy in grid_vals:
                    score = _median_min_dist(base_xy + np.array([dx, dy]))
                    if score < best[0]:
                        best = (score, float(deg), bool(flip_x), bool(flip_y), float(dx), float(dy))

    print(f"[INFO] Best Fit: Rot={best[1]}, Flip={best[2]}/{best[3]}, Offset=({best[4]:.1f}, {best[5]:.1f})")
    return best[1], best[2], best[3], best[4], best[5]


def check_estimate_intersection_center(
    raw_latest: Path,
    city: str,
    recording: Optional[str] = None,
    max_lanes: int = 256,
    bin_size_m: float = 3.0,
    min_count: int = 6,
    agent_rotation: str = "0",
    agent_flip: str = "none",
    snap_agents: str = "none",
    snap_max_dist_m: float = 6.0,
):
    # Step 0: Imports
    try:
        from data_processing.sind.preprocess_sind_dataset import (
            estimate_intersection_center,
            parse_lanelet_osm,
            read_tracks,
            build_agents_at_frame # Ensure this is imported
        )
    except ModuleNotFoundError:
         # Fallback for local run
        from preprocess_sind_dataset import estimate_intersection_center, parse_lanelet_osm, read_tracks, build_agents_at_frame

    try:
        from utils.viz import plot_scene
    except ModuleNotFoundError:
        plot_scene = None

    # Step 1: Paths
    raw_latest = Path(raw_latest)
    if not raw_latest.exists():
        raise FileNotFoundError(f"raw_latest not found: {raw_latest}")

    city_dir = raw_latest / city
    if not city_dir.exists():
        raise FileNotFoundError(f"City dir not found: {city_dir}")

    osm_candidates = sorted(city_dir.glob("*.osm"))
    if len(osm_candidates) == 0:
        raise FileNotFoundError(f"No .osm found under: {city_dir}")
    osm_path = osm_candidates[0]

    # Step 2: Load Map
    road_points_raw, lane_types_base, _ = parse_lanelet_osm(osm_path, max_lanes=max_lanes)

    # Step 3: Load Tracks
    rec_dir = city_dir / recording
    veh_df = read_tracks(rec_dir / "Veh_smoothed_tracks.csv", True)
    ped_df = read_tracks(rec_dir / "Ped_smoothed_tracks.csv", False)
    
    # Calculate Centers
    ref_xy = None
    if len(veh_df) > 0:
        ref_xy = veh_df[["x", "y"]].mean().to_numpy()

    center_xy = estimate_intersection_center(
        road_points_raw,
        ref_xy=ref_xy,
        bin_size_m=bin_size_m,
        min_count=min_count,
    )
    if center_xy is None:
        center_xy = np.asarray(road_points_raw.reshape(-1, 2).mean(axis=0), dtype=np.float64)

    # Step 4: Process Frame & Apply Fix
    if veh_df is not None and ped_df is not None:
        frames = np.sort(veh_df["frame_id"].unique().astype(int))
        frame_id = int(frames[0])
        agent_states, agent_types = build_agents_at_frame(veh_df, ped_df, frame_id)

        # Center Map & Agents
        road_points = road_points_raw - center_xy[None, None, :]
        agent_states = agent_states.copy()
        agent_states[:, 0] -= center_xy[0]
        agent_states[:, 1] -= center_xy[1]

        # --- UPDATED AUTO-TRANSFORM LOGIC ---
        agent_rotation_deg = 0.0
        agent_flip_x = False
        agent_flip_y = False
        best_dx = 0.0
        best_dy = 0.0

        auto_transform = (str(agent_rotation).lower() == "auto") or (str(agent_flip).lower() == "auto")
        
        if auto_transform:
            if agent_states.shape[0] > 0:
                agent_xy_search = agent_states[:, :2].astype(np.float64, copy=True)
                # Call the NEW local function
                agent_rotation_deg, agent_flip_x, agent_flip_y, best_dx, best_dy = _estimate_agent_transform(
                    agent_xy_search, road_points
                )
        else:
            agent_rotation_deg = float(agent_rotation)
            if "x" in str(agent_flip).lower(): agent_flip_x = True
            if "y" in str(agent_flip).lower(): agent_flip_y = True

        # --- APPLY TRANSFORMATIONS ---
        if agent_states.shape[0] > 0:
            # 1. Flip
            if agent_flip_x:
                agent_states[:, 0] *= -1.0
                agent_states[:, 3] *= -1.0
            if agent_flip_y:
                agent_states[:, 1] *= -1.0
                agent_states[:, 4] *= -1.0
            
            # 2. Rotate
            if agent_rotation_deg != 0.0:
                rad = np.deg2rad(agent_rotation_deg)
                c, s = np.cos(rad), np.sin(rad)
                rot = np.array([[c, -s], [s, c]], dtype=np.float64)
                agent_states[:, :2] = agent_states[:, :2] @ rot.T
                headings = agent_states[:, 3:5] @ rot.T
                agent_states[:, 3] = headings[:, 0]
                agent_states[:, 4] = headings[:, 1]

            # 3. Translate (CRITICAL FIX)
            agent_states[:, 0] += best_dx
            agent_states[:, 1] += best_dy


        # Visualization
        if plot_scene:
            agent_type_labels = np.argmax(agent_types, axis=1) if agent_types.ndim == 2 else agent_types
            agent_type_labels = np.where(agent_type_labels == 2, 0, agent_type_labels)

            agent_states = _snap_vehicle_agents_to_lanes(
                agent_states,
                agent_type_labels,
                road_points,
                mode=snap_agents,
                max_dist_m=float(snap_max_dist_m),
            )

            out_dir = Path("debug_plots")
            out_dir.mkdir(parents=True, exist_ok=True)
            out_name = f"sind_{city}_{recording}_FIXED.png"

            plot_scene(
                agent_states=agent_states,
                road_points=road_points,
                agent_types=agent_type_labels,
                lane_types=lane_types_base,
                name=out_name,
                save_dir=str(out_dir),
                return_fig=False,
                adaptive_limits=True,
                route=None,
            )
            print("wrote plot:", out_dir / out_name)

    return center_xy


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_latest", type=str, required=True)
    ap.add_argument("--city", type=str, required=True)
    ap.add_argument("--recording", type=str, default=None)
    ap.add_argument("--max_lanes", type=int, default=256)
    ap.add_argument("--bin_size_m", type=float, default=3.0)
    ap.add_argument("--min_count", type=int, default=6)
    ap.add_argument("--agent_rotation", type=str, default="auto")
    ap.add_argument("--agent_flip", type=str, default="auto")
    ap.add_argument("--snap_agents", type=str, default="none")
    ap.add_argument("--snap_max_dist_m", type=float, default=6.0)
    args = ap.parse_args()

    check_estimate_intersection_center(
        raw_latest=Path(args.raw_latest),
        city=args.city,
        recording=args.recording,
        max_lanes=int(args.max_lanes),
        bin_size_m=float(args.bin_size_m),
        min_count=int(args.min_count),
        agent_rotation=str(args.agent_rotation),
        agent_flip=str(args.agent_flip),
        snap_agents=str(args.snap_agents),
        snap_max_dist_m=float(args.snap_max_dist_m),
    )


if __name__ == "__main__":
    main()