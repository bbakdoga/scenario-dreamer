import argparse
import numpy as np
from pathlib import Path
import random
import re

# 1. Import your modular data processing code
from data_processing.sind.io_utils import parse_lanelet_osm, read_tracks
from data_processing.sind.geometry import (
    estimate_agent_transform,
    apply_agent_transform_inplace,
    estimate_intersection_center,
)
from data_processing.sind.features import build_agents_at_frame

# 2. Import your viz tool
from utils.viz import render_state, generate_video
def _next_call_index(output_dir: Path, base_name: str) -> int:
    """
    Returns next call index for files like:
      {base_name}.mp4
      {base_name}_001.mp4
      {base_name}_002.mp4
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    max_idx = 0
    # legacy unsuffixed file or directory counts as call 1
    if (output_dir / f"{base_name}.mp4").exists():
        max_idx = max(max_idx, 1)
    if (output_dir / base_name).exists():
        max_idx = max(max_idx, 1)

    rx = re.compile(rf"^{re.escape(base_name)}_(\d+)(?:\.mp4)?$")
    for p in output_dir.glob(f"{base_name}_*"):
        m = rx.match(p.name)
        if m:
            max_idx = max(max_idx, int(m.group(1)))

    return max_idx + 1
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_latest", required=True)
    parser.add_argument("--city", required=True)
    parser.add_argument("--recording", required=True)
    parser.add_argument("--frames", type=int, default=10, help="Number of random frames to check")
    args = parser.parse_args()

    raw_path = Path(args.raw_latest)
    city_dir = raw_path / args.city
    rec_dir = city_dir / args.recording
    
    output_dir = Path("video_frames")
    video_base_name = f"{args.city}_{args.recording}_random_check"
    call_idx = _next_call_index(output_dir, video_base_name)
    video_name = f"{video_base_name}_{call_idx:03d}"

    print(f"--- Generating Check: {video_name} ({args.frames} random frames) ---")

    # --- 1. LOAD DATA ---
    print("1. Loading Map and Tracks...")
    osm_path = list(city_dir.glob("*.osm"))[0]
    road_points, lane_types, _ = parse_lanelet_osm(osm_path)
    
    veh_df = read_tracks(rec_dir / "Veh_smoothed_tracks.csv", True)
    ped_df = read_tracks(rec_dir / "Ped_smoothed_tracks.csv", False)
    
    # Get all frames
    all_frames = sorted(veh_df["frame_id"].unique())
    
    # --- RANDOM SELECTION ---
    n = int(args.frames)
    if len(all_frames) <= n:
        frames_to_render = all_frames
        start_idx = 0
    else:
        start_idx = random.randint(0, len(all_frames) - n)
        frames_to_render = all_frames[start_idx:start_idx + n]

    print(f"   Start index: {start_idx}")
    print(f"   Selected contiguous frames: {frames_to_render[0]} -> {frames_to_render[-1]} (count={len(frames_to_render)})")

    # Match the main preprocess pipeline:
    # 1) center around the estimated intersection
    # 2) estimate a single global agent->map transform over the whole recording
    ref_candidates = []
    if len(veh_df) > 0:
        ref_candidates.append(
            np.array([float(veh_df["x"].mean()), float(veh_df["y"].mean())], dtype=np.float64)
        )
    if len(ped_df) > 0:
        ref_candidates.append(
            np.array([float(ped_df["x"].mean()), float(ped_df["y"].mean())], dtype=np.float64)
        )
    ref_xy = np.stack(ref_candidates, axis=0).mean(axis=0) if len(ref_candidates) > 0 else None

    center_xy = estimate_intersection_center(road_points, ref_xy=ref_xy)
    if center_xy is None:
        center_xy = road_points.reshape(-1, 2).mean(axis=0)

    road_points_viz = road_points - center_xy

    agent_xy_parts = []
    if len(veh_df) > 0:
        agent_xy_parts.append(veh_df[["x", "y"]].to_numpy(dtype=np.float64, copy=True))
    if len(ped_df) > 0:
        agent_xy_parts.append(ped_df[["x", "y"]].to_numpy(dtype=np.float64, copy=True))

    rot, flip_x, flip_y, dx, dy = 0.0, False, False, 0.0, 0.0
    if len(agent_xy_parts) > 0:
        agent_xy = np.concatenate(agent_xy_parts, axis=0)
        agent_xy = agent_xy - center_xy[None, :]
        rot, flip_x, flip_y, dx, dy = estimate_agent_transform(
            agent_xy,
            road_points_viz,
        )

    print(f"   -> Alignment Locked: center=({center_xy[0]:.2f}, {center_xy[1]:.2f}), dx={dx:.2f}, dy={dy:.2f}")

    # --- 3. RENDER LOOP ---
    print(f"3. Rendering {len(frames_to_render)} frames...")
    
    # Pre-calculate lane mask (1 for valid points, 0 for padding)
    lanes_mask = (np.abs(road_points_viz).sum(axis=-1) > 0).astype(int)

    for i, frame_id in enumerate(frames_to_render):
        # Build agents
        agents, agent_types = build_agents_at_frame(veh_df, ped_df, frame_id)
        
        # Match preprocess: center first, then apply global transform.
        agents[:, 0] -= center_xy[0]
        agents[:, 1] -= center_xy[1]
        apply_agent_transform_inplace(
            agents,
            rotation_rad=np.deg2rad(rot),
            flip_x=flip_x,
            flip_y=flip_y,
            dx=dx,
            dy=dy,
        )

        _push_parked_outside_lanes(
            agents,
            agent_types,
            road_points_viz,
            speed_thresh=0.35,
            lane_half_width_m=1.8,
            shoulder_extra_m=0.8,
        )

        agents_render, agent_types_render = _to_render_state_inputs(agents, agent_types)

        render_state(
            agent_states=agents_render,
            agent_types=agent_types_render,
            route=None,
            lanes=road_points_viz,
            lanes_mask=lanes_mask,
            t=i,
            name=video_name,
            lane_types=lane_types,
            lightweight=True
        )
        
        print(f"   ... Rendered Frame {frame_id} ({i+1}/{len(frames_to_render)})")

    # --- 4. COMPILE VIDEO ---
    print("4. Compiling MP4...")
    try:
        generate_video(video_name, str(output_dir), delete_images=False)
        print(f"Done! Video saved to: {output_dir}/{video_name}.mp4")
    except ImportError as e:
        print(f"Skipping MP4 generation: {e}")
        print(f"Frames are still available in: {output_dir}/{video_name}")

def _push_parked_outside_lanes(
    agents: np.ndarray,
    agent_types: np.ndarray,
    road_points_viz: np.ndarray,
    speed_thresh: float = 0.35,
    lane_half_width_m: float = 1.8,
    shoulder_extra_m: float = 0.8,
) -> None:
    """
    In-place visualization tweak:
    move parked vehicles to the nearest lane shoulder.
    """
    if agents.size == 0 or road_points_viz.size == 0:
        return

    seg_a = road_points_viz[:, :-1, :].reshape(-1, 2).astype(np.float64, copy=False)
    seg_b = road_points_viz[:, 1:, :].reshape(-1, 2).astype(np.float64, copy=False)
    seg_ab = seg_b - seg_a
    seg_ab2 = np.sum(seg_ab * seg_ab, axis=1)
    seg_ab2 = np.maximum(seg_ab2, 1e-12)

    type_labels = np.argmax(agent_types, axis=1)  # vehicle=0 in build_agents_at_frame
    offset = float(lane_half_width_m + shoulder_extra_m)

    for i in range(agents.shape[0]):
        is_vehicle = int(type_labels[i]) == 0
        is_parked = float(agents[i, 2]) <= float(speed_thresh)
        if not (is_vehicle and is_parked):
            continue

        p = agents[i, :2].astype(np.float64, copy=False)
        ap = p[None, :] - seg_a
        t = np.sum(ap * seg_ab, axis=1) / seg_ab2
        t = np.clip(t, 0.0, 1.0)
        proj = seg_a + seg_ab * t[:, None]

        d = proj - p[None, :]
        d2 = np.sum(d * d, axis=1)
        j = int(np.argmin(d2))

        tangent = seg_ab[j]
        tn = float(np.linalg.norm(tangent))
        if tn < 1e-9:
            continue
        tangent = tangent / tn

        # normal to lane
        n = np.array([-tangent[1], tangent[0]], dtype=np.float64)

        # choose outward side (away from map center at origin in viz frame)
        if float(np.dot(n, proj[j])) < 0.0:
            n = -n

        new_xy = proj[j] + offset * n
        agents[i, 0] = float(new_xy[0])
        agents[i, 1] = float(new_xy[1])

def _to_render_state_inputs(agents: np.ndarray, agent_types: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert local SiND agent tensors into the convention expected by utils.viz.render_state().

    - states: [x,y,speed,cos,sin,length,width] -> [x,y,vx,vy,heading,length,width,exist]
    - types:  [vehicle,pedestrian,cyclist] -> [unused,vehicle,pedestrian,static/cyclist]
    - ego:    build_agents_at_frame places ego at index 0, but render_state highlights the last row
    """
    out = np.zeros((agents.shape[0], 8), dtype=np.float64)
    out[:, 0] = agents[:, 0]
    out[:, 1] = agents[:, 1]
    out[:, 2] = agents[:, 2] * agents[:, 3]  # vx
    out[:, 3] = agents[:, 2] * agents[:, 4]  # vy
    out[:, 4] = np.arctan2(agents[:, 4], agents[:, 3])  # heading rad
    out[:, 5] = agents[:, 5]
    out[:, 6] = agents[:, 6]
    out[:, 7] = 1.0

    types_out = np.zeros((agent_types.shape[0], 4), dtype=np.float64)
    if agent_types.shape[1] >= 1:
        types_out[:, 1] = agent_types[:, 0]  # vehicles
    if agent_types.shape[1] >= 2:
        types_out[:, 2] = agent_types[:, 1]  # pedestrians
    if agent_types.shape[1] >= 3:
        types_out[:, 3] = agent_types[:, 2]  # cyclists/static-like in render_state palette

    # Move ego (row 0) to the last row so render_state highlights the correct agent.
    if out.shape[0] > 1:
        out = np.concatenate([out[1:], out[:1]], axis=0)
        types_out = np.concatenate([types_out[1:], types_out[:1]], axis=0)

    return out, types_out

if __name__ == "__main__":
    main()
