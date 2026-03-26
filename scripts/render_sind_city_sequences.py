#!/usr/bin/env python3

import argparse
import json
import math
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from data_processing.sind.features import build_agents_at_frame
from data_processing.sind.geometry import (
    apply_agent_transform_inplace,
    crop_lanes_by_radius,
    estimate_agent_transform,
    estimate_intersection_center,
    push_parked_vehicles_to_shoulder_inplace,
)
from data_processing.sind.io_utils import parse_lanelet_osm, read_tracks
from data_processing.sind.preprocess import _detect_parked_vehicle_track_ids
from utils.viz import plot_scene


def _as_labels(x: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if x is None:
        return None
    arr = np.asarray(x)
    if arr.ndim == 2:
        return np.argmax(arr, axis=-1)
    return arr


def _agent_states_for_plot(agent_states: np.ndarray) -> np.ndarray:
    arr = np.asarray(agent_states)
    if arr.ndim != 2 or arr.shape[1] < 7:
        raise ValueError(f"Unexpected agent_states shape: {arr.shape}")

    c3 = arr[:, 3]
    c4 = arr[:, 4]
    if np.all(np.isfinite(c3)) and np.all(np.isfinite(c4)) and np.max(np.abs(c3)) <= 1.2 and np.max(np.abs(c4)) <= 1.2:
        return arr[:, :7].astype(np.float64)

    x = arr[:, 0]
    y = arr[:, 1]
    vx = arr[:, 2]
    vy = arr[:, 3]
    heading = arr[:, 4]
    length = arr[:, 5]
    width = arr[:, 6]
    speed = np.sqrt(vx ** 2 + vy ** 2)
    cos_h = np.cos(heading)
    sin_h = np.sin(heading)
    out = np.stack([x, y, speed, cos_h, sin_h, length, width], axis=-1)
    return out.astype(np.float64)


def _pick_cities(raw_latest: Path, cities_arg: Optional[str]) -> List[str]:
    if cities_arg:
        return [c.strip() for c in cities_arg.split(",") if c.strip()]
    return sorted([p.name for p in raw_latest.iterdir() if p.is_dir()])


def _pick_recordings(city_dir: Path) -> List[str]:
    recs: List[str] = []
    for p in sorted(city_dir.iterdir()):
        if not p.is_dir():
            continue
        veh_path = p / "Veh_smoothed_tracks.csv"
        ped_path = p / "Ped_smoothed_tracks.csv"
        if veh_path.exists() and ped_path.exists():
            recs.append(p.name)
    return recs


def _choose_center(road_points_raw: np.ndarray, veh_df, ped_df, center_mode: str, bin_size_m: float, min_count: int) -> np.ndarray:
    map_mean_center = road_points_raw.reshape(-1, 2).mean(axis=0) if road_points_raw.size > 0 else np.zeros(2, dtype=np.float64)
    if center_mode == "none":
        return np.zeros(2, dtype=np.float64)
    if center_mode == "map_mean":
        return np.asarray(map_mean_center, dtype=np.float64)

    ref_xy = None
    try:
        ref_candidates = []
        if len(veh_df) > 0:
            ref_candidates.append(np.array([float(veh_df["x"].mean()), float(veh_df["y"].mean())], dtype=np.float64))
        if len(ped_df) > 0:
            ref_candidates.append(np.array([float(ped_df["x"].mean()), float(ped_df["y"].mean())], dtype=np.float64))
        if ref_candidates:
            ref_xy = np.stack(ref_candidates, axis=0).mean(axis=0)
            if not np.all(np.isfinite(ref_xy)):
                ref_xy = None
    except Exception:
        ref_xy = None

    center_xy = estimate_intersection_center(
        road_points_raw,
        ref_xy=ref_xy,
        bin_size_m=bin_size_m,
        min_count=min_count,
    )
    if center_xy is None:
        center_xy = np.asarray(map_mean_center, dtype=np.float64)
    return np.asarray(center_xy, dtype=np.float64)


def _build_agent_transform(
    veh_df,
    ped_df,
    center_xy: np.ndarray,
    road_points: np.ndarray,
    agent_rotation: str,
    agent_flip: str,
) -> Tuple[float, bool, bool, float, float]:
    candidate_degs = (0.0,)
    if agent_rotation == "auto":
        candidate_degs = (0.0, 90.0, 180.0, 270.0)
    else:
        candidate_degs = (float(agent_rotation),)

    candidate_flips = ((False, False),)
    if agent_flip == "auto":
        candidate_flips = ((False, False), (True, False), (False, True), (True, True))
    elif agent_flip == "x":
        candidate_flips = ((True, False),)
    elif agent_flip == "y":
        candidate_flips = ((False, True),)
    elif agent_flip == "xy":
        candidate_flips = ((True, True),)

    auto_transform = (agent_rotation == "auto") or (agent_flip == "auto")
    if not auto_transform:
        rot_deg = float(agent_rotation)
        flip_x = agent_flip in ("x", "xy")
        flip_y = agent_flip in ("y", "xy")
        return rot_deg, flip_x, flip_y, 0.0, 0.0

    agent_xy_parts = []
    if len(veh_df) > 0:
        agent_xy_parts.append(veh_df[["x", "y"]].to_numpy(dtype=np.float64, copy=True))
    if len(ped_df) > 0:
        agent_xy_parts.append(ped_df[["x", "y"]].to_numpy(dtype=np.float64, copy=True))
    if not agent_xy_parts:
        return 0.0, False, False, 0.0, 0.0

    agent_xy = np.concatenate(agent_xy_parts, axis=0)
    agent_xy = agent_xy - center_xy[None, :]
    return estimate_agent_transform(
        agent_xy,
        road_points,
        candidate_degs=candidate_degs,
        candidate_flips=candidate_flips,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Render random sequential SiND frame sequences per city.")
    ap.add_argument("--raw_latest", type=str, default="/netscratch/akdogan/projects/scenario-dreamer/data/sind/raw_latest")
    ap.add_argument("--out_dir", type=str, default="/netscratch/akdogan/projects/scenario-dreamer/outputs/viz/viz_sind_city_sequences")
    ap.add_argument("--cities", type=str, default=None, help="Comma-separated city list. Default: all city dirs under raw_latest.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frames_per_city", type=int, default=50)
    ap.add_argument("--max_agents", type=int, default=64)
    ap.add_argument("--max_lanes", type=int, default=256)
    ap.add_argument("--lane_crop_radius_m", type=float, default=None)
    ap.add_argument("--center_mode", type=str, default="intersection", choices=["intersection", "map_mean", "none"])
    ap.add_argument("--intersection_bin_size_m", type=float, default=3.0)
    ap.add_argument("--intersection_min_count", type=int, default=6)
    ap.add_argument("--agent_rotation", type=str, default="auto", choices=["0", "90", "180", "270", "auto"])
    ap.add_argument("--agent_flip", type=str, default="auto", choices=["none", "x", "y", "xy", "auto"])
    ap.add_argument("--drop_parked_vehicles", action="store_true")
    ap.add_argument("--drop_parked_max_speed_mps", type=float, default=0.3)
    ap.add_argument("--drop_parked_max_displacement_m", type=float, default=3.0)
    ap.add_argument("--drop_parked_max_path_length_m", type=float, default=6.0)
    ap.add_argument("--drop_parked_min_lane_dist_m", type=float, default=2.0)
    ap.add_argument("--parked_to_shoulder", action="store_true")
    ap.add_argument("--parked_speed_thresh", type=float, default=0.8)
    ap.add_argument("--parked_lane_half_width_m", type=float, default=2.5)
    ap.add_argument("--parked_shoulder_extra_m", type=float, default=2.0)
    ap.add_argument("--parked_max_snap_dist_m", type=float, default=20.0)
    ap.add_argument("--parked_align_heading", action="store_true")
    ap.add_argument("--adaptive_limits", action="store_true")
    args = ap.parse_args()

    rng = np.random.default_rng(int(args.seed))
    raw_latest = Path(args.raw_latest)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    cities = _pick_cities(raw_latest, args.cities)
    summary = []

    for city in cities:
        city_dir = raw_latest / city
        if not city_dir.exists():
            print(f"[WARN] Missing city dir: {city_dir}")
            continue

        recs = _pick_recordings(city_dir)
        if not recs:
            print(f"[WARN] No valid recordings for city: {city}")
            continue

        rec = recs[int(rng.integers(0, len(recs)))]
        rec_dir = city_dir / rec
        veh_path = rec_dir / "Veh_smoothed_tracks.csv"
        ped_path = rec_dir / "Ped_smoothed_tracks.csv"
        veh_df = read_tracks(veh_path, has_leading_index_col=True)
        ped_df = read_tracks(ped_path, has_leading_index_col=False)

        osm_candidates = sorted(city_dir.glob("*.osm"))
        if not osm_candidates:
            print(f"[WARN] No OSM map for city: {city}")
            continue
        road_points_raw, lane_types_base, _ = parse_lanelet_osm(osm_candidates[0], max_lanes=int(args.max_lanes))

        center_xy = _choose_center(
            road_points_raw=road_points_raw,
            veh_df=veh_df,
            ped_df=ped_df,
            center_mode=args.center_mode,
            bin_size_m=float(args.intersection_bin_size_m),
            min_count=int(args.intersection_min_count),
        )

        road_points = road_points_raw - center_xy[None, None, :]
        road_points, lane_types_base = crop_lanes_by_radius(
            road_points,
            lane_types_base,
            radius_m=args.lane_crop_radius_m,
            max_lanes=int(args.max_lanes),
        )

        rot_deg, flip_x, flip_y, dx, dy = _build_agent_transform(
            veh_df=veh_df,
            ped_df=ped_df,
            center_xy=center_xy,
            road_points=road_points,
            agent_rotation=args.agent_rotation,
            agent_flip=args.agent_flip,
        )
        rot_rad = math.radians(float(rot_deg))

        if args.drop_parked_vehicles and len(veh_df) > 0:
            dropped = _detect_parked_vehicle_track_ids(
                veh_df,
                road_points=road_points,
                center_xy=center_xy,
                rotation_rad=rot_rad,
                flip_x=flip_x,
                flip_y=flip_y,
                dx=dx,
                dy=dy,
                max_speed_mps=float(args.drop_parked_max_speed_mps),
                max_displacement_m=float(args.drop_parked_max_displacement_m),
                max_path_length_m=float(args.drop_parked_max_path_length_m),
                min_lane_dist_m=float(args.drop_parked_min_lane_dist_m),
            )
            if dropped:
                veh_df = veh_df[~veh_df["track_id"].isin(dropped)].copy()
                rot_deg, flip_x, flip_y, dx, dy = _build_agent_transform(
                    veh_df=veh_df,
                    ped_df=ped_df,
                    center_xy=center_xy,
                    road_points=road_points,
                    agent_rotation=args.agent_rotation,
                    agent_flip=args.agent_flip,
                )
                rot_rad = math.radians(float(rot_deg))

        frames = np.union1d(veh_df["frame_id"].unique(), ped_df["frame_id"].unique())
        frames = np.sort(frames.astype(int))
        if frames.size == 0:
            print(f"[WARN] No frames for city={city}, rec={rec}")
            continue

        n = min(int(args.frames_per_city), int(frames.size))
        max_start = int(frames.size) - n
        start_idx = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0
        selected_frames = frames[start_idx : start_idx + n]

        city_out = out_root / city
        city_out.mkdir(parents=True, exist_ok=True)

        for seq_i, frame_id in enumerate(selected_frames):
            agent_states, agent_types = build_agents_at_frame(veh_df, ped_df, int(frame_id), max_agents=int(args.max_agents))

            if agent_states.shape[0] > 0:
                agent_states[:, 0] -= center_xy[0]
                agent_states[:, 1] -= center_xy[1]
                apply_agent_transform_inplace(
                    agent_states,
                    rotation_rad=rot_rad,
                    flip_x=flip_x,
                    flip_y=flip_y,
                    dx=dx,
                    dy=dy,
                )

                if args.parked_to_shoulder:
                    push_parked_vehicles_to_shoulder_inplace(
                        agent_states,
                        agent_types,
                        road_points,
                        speed_thresh=float(args.parked_speed_thresh),
                        lane_half_width_m=float(args.parked_lane_half_width_m),
                        shoulder_extra_m=float(args.parked_shoulder_extra_m),
                        max_snap_dist_m=float(args.parked_max_snap_dist_m),
                        align_heading=bool(args.parked_align_heading),
                    )

            agent_states_plot = _agent_states_for_plot(agent_states)
            agent_labels = _as_labels(agent_types)
            lane_labels = _as_labels(lane_types_base)

            out_name = f"{city}__{rec}__frame_{int(frame_id):06d}__seq_{seq_i:03d}.png"
            plot_scene(
                agent_states=agent_states_plot,
                road_points=road_points,
                agent_types=agent_labels,
                lane_types=lane_labels,
                name=out_name,
                save_dir=str(city_out),
                return_fig=False,
                adaptive_limits=bool(args.adaptive_limits),
                route=None,
            )

        meta = {
            "city": city,
            "recording": rec,
            "num_total_frames": int(frames.size),
            "frames_per_city": int(n),
            "start_index_in_sorted_frames": int(start_idx),
            "start_frame_id": int(selected_frames[0]),
            "end_frame_id": int(selected_frames[-1]),
            "rotation_deg": float(rot_deg),
            "flip_x": bool(flip_x),
            "flip_y": bool(flip_y),
            "translation_dx": float(dx),
            "translation_dy": float(dy),
        }
        (city_out / "sequence_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        summary.append(meta)
        print(f"[OK] city={city} rec={rec} start={meta['start_frame_id']} end={meta['end_frame_id']} -> {city_out}")

    (out_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE] Wrote sequences to: {out_root}")


if __name__ == "__main__":
    main()
