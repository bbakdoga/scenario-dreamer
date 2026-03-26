from __future__ import annotations

import argparse
import math
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from .features import build_agents_at_frame, build_lane_lane_types, full_edge_index, onehot_lane_type
from .geometry import (
    apply_agent_transform_inplace,
    crop_lanes_by_radius,
    estimate_agent_transform,
    estimate_intersection_center,
    push_parked_vehicles_to_shoulder_inplace,  # NEW
)
from .io_utils import parse_lanelet_osm, read_tracks
from .traffic_light import (
    extract_sind_tl_wide_schema,
    get_tl_frame_mapping,
    infer_tl_lane_control_map,
    load_tl_states,
    maybe_find_tl_state_csv,
    synthesize_tl_polylines_from_lanes,
    tl_state_to_lane_type,
)


def _transform_xy_points(
    xy: np.ndarray,
    *,
    center_xy: np.ndarray,
    rotation_rad: float,
    flip_x: bool,
    flip_y: bool,
    dx: float,
    dy: float,
) -> np.ndarray:
    """Apply the same centering/flip/rotation/translation used for agent states."""
    if xy is None or np.asarray(xy).size == 0:
        return np.zeros((0, 2), dtype=np.float64)

    out = np.asarray(xy, dtype=np.float64).reshape(-1, 2).copy()
    out[:, 0] -= float(center_xy[0])
    out[:, 1] -= float(center_xy[1])

    if flip_x:
        out[:, 0] *= -1.0
    if flip_y:
        out[:, 1] *= -1.0

    if float(rotation_rad) != 0.0:
        c = math.cos(float(rotation_rad))
        s = math.sin(float(rotation_rad))
        rot = np.array([[c, -s], [s, c]], dtype=np.float64)
        out = out @ rot.T

    out[:, 0] += float(dx)
    out[:, 1] += float(dy)
    return out


def _detect_parked_vehicle_track_ids(
    veh_df: pd.DataFrame,
    *,
    road_points: np.ndarray,
    center_xy: np.ndarray,
    rotation_rad: float,
    flip_x: bool,
    flip_y: bool,
    dx: float,
    dy: float,
    max_speed_mps: float,
    max_displacement_m: float,
    max_path_length_m: float,
    min_lane_dist_m: float,
) -> set:
    """
    Detect truly parked vehicle tracks conservatively.

    A track is dropped only if it:
    - stays slow for its whole lifetime,
    - barely moves over the full track, and
    - remains off-lane (so stopped vehicles in traffic are kept).
    """
    if veh_df is None or len(veh_df) == 0 or "track_id" not in veh_df.columns:
        return set()
    if road_points is None or np.asarray(road_points).size == 0:
        return set()

    lane_pts = np.asarray(road_points, dtype=np.float64).reshape(-1, 2)
    lane_pts = lane_pts[np.isfinite(lane_pts).all(axis=1)]
    if lane_pts.size == 0:
        return set()

    dropped = set()

    for track_id, grp in veh_df.groupby("track_id", sort=False):
        if len(grp) <= 1:
            continue

        if "frame_id" in grp.columns:
            grp = grp.sort_values("frame_id")

        xy = grp[["x", "y"]].to_numpy(dtype=np.float64, copy=True)
        xy = _transform_xy_points(
            xy,
            center_xy=center_xy,
            rotation_rad=rotation_rad,
            flip_x=flip_x,
            flip_y=flip_y,
            dx=dx,
            dy=dy,
        )

        if xy.shape[0] == 0:
            continue

        if "vx" in grp.columns and "vy" in grp.columns:
            speeds = np.sqrt(
                np.square(grp["vx"].to_numpy(dtype=np.float64, copy=False))
                + np.square(grp["vy"].to_numpy(dtype=np.float64, copy=False))
            )
            max_speed = float(np.max(speeds)) if speeds.size > 0 else 0.0
        else:
            max_speed = 0.0

        if "timestamp_ms" in grp.columns:
            ts = grp["timestamp_ms"].to_numpy(dtype=np.float64, copy=False)
            duration_s = float((ts[-1] - ts[0]) / 1000.0) if ts.size > 1 else 0.0
        else:
            duration_s = 0.0

        displacement = float(np.linalg.norm(xy[-1] - xy[0]))
        if xy.shape[0] > 1:
            step = xy[1:] - xy[:-1]
            path_length = float(np.sum(np.linalg.norm(step, axis=1)))
        else:
            path_length = 0.0

        # Sample long tracks to keep distance checks cheap.
        xy_eval = xy
        if xy.shape[0] > 32:
            idx = np.linspace(0, xy.shape[0] - 1, 32, dtype=np.int64)
            xy_eval = xy[idx]

        diff = xy_eval[:, None, :] - lane_pts[None, :, :]
        d2 = np.sum(diff * diff, axis=-1)
        lane_dists = np.sqrt(np.min(d2, axis=1))
        median_lane_dist = float(np.median(lane_dists)) if lane_dists.size > 0 else 0.0

        is_parked = (
            max_speed <= float(max_speed_mps)
            and displacement <= float(max_displacement_m)
            and path_length <= float(max_path_length_m)
            and median_lane_dist >= float(min_lane_dist_m)
        )

        # Also drop vehicles that are effectively frozen for a long time, even if
        # they sit close to a lane centerline. This catches curbside/blocked cars
        # that the lane-distance heuristic would otherwise keep.
        is_long_static = (
            duration_s >= 60.0
            and max_speed <= min(float(max_speed_mps), 0.10)
            and displacement <= min(float(max_displacement_m), 1.0)
            and path_length <= min(float(max_path_length_m), 1.5)
        )

        if is_parked or is_long_static:
            dropped.add(track_id)

    return dropped


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_latest", type=str, required=True)
    ap.add_argument("--splits_dir", type=str, required=True)
    ap.add_argument("--out_root", type=str, required=True)
    ap.add_argument(
        "--splits",
        type=str,
        default="train,val,test",
        help="Comma-separated list of splits to process. Use 'train' to put everything into training.",
    )
    ap.add_argument(
        "--center_mode",
        type=str,
        default="intersection",
        choices=["intersection", "map_mean", "none"],
        help=(
            "How to center coordinates before writing pickles. "
            "'intersection' (recommended) uses lane endpoint clusters per recording. "
            "'map_mean' uses mean of all lane points (previous behavior). "
            "'none' leaves coordinates as-is."
        ),
    )
    ap.add_argument(
        "--intersection_bin_size_m",
        type=float,
        default=3.0,
        help="Grid bin size (meters) used to cluster lane endpoints when center_mode=intersection.",
    )
    ap.add_argument(
        "--intersection_min_count",
        type=int,
        default=6,
        help="Minimum number of lane endpoints in a bin to consider it an intersection candidate.",
    )
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--max_agents", type=int, default=64)
    ap.add_argument("--max_lanes", type=int, default=256)
    ap.add_argument(
        "--agent_rotation",
        type=str,
        default="0",
        choices=["0", "90", "180", "270", "auto"],
        help=(
            "Rotate agent positions/headings by this many degrees CCW to align with map. "
            "Use 'auto' to pick the best among 0/90/180/270 based on median distance to lane centerlines."
        ),
    )
    ap.add_argument(
        "--agent_flip",
        type=str,
        default="none",
        choices=["none", "x", "y", "xy", "auto"],
        help=(
            "Optionally mirror agents across axes. "
            "'x' mirrors across the y-axis, 'y' mirrors across the x-axis. "
            "Use 'auto' to search across flips + rotations."
        ),
    )
    ap.add_argument(
        "--agent_translation_auto",
        action="store_true",
        help=(
            "Estimate only a translation offset (dx, dy) for agent alignment. "
            "Rotation/flip are fixed to the explicit --agent_rotation/--agent_flip values "
            "(if those are set to 'auto', they are treated as 0 and 'none')."
        ),
    )
    ap.add_argument(
        "--lane_crop_radius_m",
        type=float,
        default=None,
        help=(
            "Optional map crop radius (meters) around the chosen center. "
            "If set, keeps only lane polylines whose closest point is within this radius. "
            "Helps reduce clutter and improves learning/visualization."
        ),
    )
    ap.add_argument("--max_scenes_per_record", type=int, default=300)
    ap.add_argument(
        "--include_traffic_lights",
        action="store_true",
        help=(
            "Include traffic-light state on controlled lanes (best-effort). If a per-record TL state CSV "
            "is not found, all controlled lanes default to red_light."
        ),
    )
    ap.add_argument(
        "--synthesize_tl_when_missing",
        action="store_true",
        help=(
            "If OSM has no traffic-light geometry, synthesize TL polylines from lane geometry "
            "using TL IDs discovered in the state CSV."
        ),
    )
    ap.add_argument(
        "--debug_tl",
        action="store_true",
        help="Print traffic-light debug stats (ID matching, frame coverage, label distribution).",
    )
    ap.add_argument(
        "--debug_tl_max_frames",
        type=int,
        default=10,
        help="Maximum number of frames per recording to print per-frame TL debug lines for (when --debug_tl).",
    )
    ap.add_argument(
        "--parked_to_shoulder",
        action="store_true",
        help="Move parked vehicles to lane shoulders (dataset-space transform).",
    )
    ap.add_argument(
        "--parked_speed_thresh",
        type=float,
        default=0.35,
        help="Vehicle speed threshold (m/s) to classify parked.",
    )
    ap.add_argument(
        "--parked_lane_half_width_m",
        type=float,
        default=1.8,
        help="Assumed half lane width in meters for shoulder offset.",
    )
    ap.add_argument(
        "--parked_shoulder_extra_m",
        type=float,
        default=0.8,
        help="Extra shoulder offset in meters beyond lane half width.",
    )
    ap.add_argument(
        "--parked_max_snap_dist_m",
        type=float,
        default=10.0,
        help="Maximum distance to nearest lane for applying parked shoulder move.",
    )
    ap.add_argument(
        "--parked_align_heading",
        action="store_true",
        help="Also align parked vehicle heading to nearest lane tangent.",
    )
    ap.add_argument(
        "--drop_parked_vehicles",
        action="store_true",
        help=(
            "Drop likely parked vehicle tracks entirely. "
            "Uses a conservative whole-track heuristic so vehicles stopped at lights/traffic remain."
        ),
    )
    ap.add_argument(
        "--drop_parked_max_speed_mps",
        type=float,
        default=1.0,
        help="Maximum per-track speed (m/s) for a vehicle to be considered parked.",
    )
    ap.add_argument(
        "--drop_parked_max_displacement_m",
        type=float,
        default=6.0,
        help="Maximum start-to-end displacement (m) for a parked vehicle track.",
    )
    ap.add_argument(
        "--drop_parked_max_path_length_m",
        type=float,
        default=8.0,
        help="Maximum total path length (m) for a parked vehicle track.",
    )
    ap.add_argument(
        "--drop_parked_min_lane_dist_m",
        type=float,
        default=3.0,
        help="Minimum median distance from lane centerlines (m) for a slow track to count as parked.",
    )
    return ap


def main(argv: Optional[List[str]] = None) -> None:
    ap = build_argparser()
    args = ap.parse_args(argv)

    raw_latest = Path(args.raw_latest)
    splits_dir = Path(args.splits_dir)
    out_root = Path(args.out_root)

    map_cache = {}

    def city_map_path(city: str) -> Path:
        cdir = raw_latest / city
        osm = list(cdir.glob("*.osm"))
        if len(osm) == 0:
            raise FileNotFoundError(f"No .osm map found in {cdir}")
        return osm[0]

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    global_idx = 0

    tl_global = {
        "records": 0,
        "records_with_tl_osm": 0,
        "records_with_tl_synth": 0,
        "records_with_tl_csv": 0,
        "records_with_any_labeled": 0,
        "frames": 0,
        "frames_with_any_labeled": 0,
        "labeled_lanes": 0,
        "missing_state_entries": 0,
        "label_green": 0,
        "label_red": 0,
        "label_yellow": 0,
    }

    for split in splits:
        split_file = splits_dir / f"{split}.txt"
        if not split_file.exists():
            continue

        split_list = split_file.read_text().strip().splitlines()
        out_dir = out_root / split
        out_dir.mkdir(parents=True, exist_ok=True)

        for item in split_list:
            item = str(item).strip()
            if not item or item.startswith("#"):
                continue

            if "/" in item:
                rec_items = [item]
            else:
                city_dir = raw_latest / item
                if not city_dir.exists():
                    print(f"[WARN] Skipping unknown city split entry: {item!r}")
                    continue
                rec_items = [f"{item}/{p.name}" for p in sorted(city_dir.iterdir()) if p.is_dir()]
                if len(rec_items) == 0:
                    print(f"[WARN] No recordings found under city: {item!r}")
                    continue

            for rec_item in rec_items:
                city, rec = rec_item.split("/", 1)
                rec_dir = raw_latest / city / rec

                veh_path = rec_dir / "Veh_smoothed_tracks.csv"
                ped_path = rec_dir / "Ped_smoothed_tracks.csv"
                if not veh_path.exists() or not ped_path.exists():
                    continue

                veh_df = read_tracks(veh_path, has_leading_index_col=True)
                ped_df = read_tracks(ped_path, has_leading_index_col=False)

                if city not in map_cache:
                    osm_path = city_map_path(city)
                    road_points_raw, lane_types_base, tl_polys_by_id = parse_lanelet_osm(
                        osm_path, max_lanes=args.max_lanes
                    )
                    map_mean_center = (
                        road_points_raw.reshape(-1, 2).mean(axis=0)
                        if road_points_raw.size > 0
                        else np.zeros(2, dtype=np.float64)
                    )
                    map_cache[city] = (road_points_raw, lane_types_base, tl_polys_by_id, map_mean_center)

                road_points_raw, lane_types_base, tl_polys_by_id, map_mean_center = map_cache[city]

                if args.center_mode == "none":
                    center_xy = np.zeros(2, dtype=np.float64)
                elif args.center_mode == "map_mean":
                    center_xy = np.asarray(map_mean_center, dtype=np.float64)
                else:
                    ref_xy = None
                    try:
                        ref_candidates = []
                        if len(veh_df) > 0:
                            ref_candidates.append(
                                np.array([float(veh_df["x"].mean()), float(veh_df["y"].mean())], dtype=np.float64)
                            )
                        if len(ped_df) > 0:
                            ref_candidates.append(
                                np.array([float(ped_df["x"].mean()), float(ped_df["y"].mean())], dtype=np.float64)
                            )
                        if len(ref_candidates) > 0:
                            ref_xy = np.stack(ref_candidates, axis=0).mean(axis=0)
                            if not np.all(np.isfinite(ref_xy)):
                                ref_xy = None
                    except Exception:
                        ref_xy = None

                    center_xy = estimate_intersection_center(
                        road_points_raw,
                        ref_xy=ref_xy,
                        bin_size_m=args.intersection_bin_size_m,
                        min_count=args.intersection_min_count,
                    )
                    if center_xy is None:
                        center_xy = np.asarray(map_mean_center, dtype=np.float64)

                road_points = road_points_raw - center_xy[None, None, :]
                road_points, lane_types_base = crop_lanes_by_radius(
                    road_points,
                    lane_types_base,
                    radius_m=args.lane_crop_radius_m,
                    max_lanes=args.max_lanes,
                )

                agent_rotation_deg = 0.0
                agent_flip_x = False
                agent_flip_y = False
                best_dx = 0.0
                best_dy = 0.0
                candidate_degs = (0.0,)
                candidate_flips = ((False, False),)

                if args.agent_rotation == "auto":
                    candidate_degs = (0.0, 90.0, 180.0, 270.0)
                else:
                    candidate_degs = (float(args.agent_rotation),)

                if args.agent_flip == "auto":
                    candidate_flips = (
                        (False, False),
                        (True, False),
                        (False, True),
                        (True, True),
                    )
                elif args.agent_flip == "x":
                    candidate_flips = ((True, False),)
                elif args.agent_flip == "y":
                    candidate_flips = ((False, True),)
                elif args.agent_flip == "xy":
                    candidate_flips = ((True, True),)

                # Optional translation-only auto-alignment: estimate only (dx, dy) while
                # keeping rotation/flip fixed.
                if args.agent_translation_auto:
                    if args.agent_rotation == "auto":
                        candidate_degs = (0.0,)
                    else:
                        candidate_degs = (float(args.agent_rotation),)

                    if args.agent_flip == "auto":
                        candidate_flips = ((False, False),)
                    elif args.agent_flip == "x":
                        candidate_flips = ((True, False),)
                    elif args.agent_flip == "y":
                        candidate_flips = ((False, True),)
                    elif args.agent_flip == "xy":
                        candidate_flips = ((True, True),)
                    else:
                        candidate_flips = ((False, False),)

                auto_transform = (
                    args.agent_translation_auto
                    or (args.agent_rotation == "auto")
                    or (args.agent_flip == "auto")
                )
                if auto_transform:
                    agent_xy_parts = []
                    if len(veh_df) > 0:
                        agent_xy_parts.append(veh_df[["x", "y"]].to_numpy(dtype=np.float64, copy=True))
                    if len(ped_df) > 0:
                        agent_xy_parts.append(ped_df[["x", "y"]].to_numpy(dtype=np.float64, copy=True))

                    if len(agent_xy_parts) > 0:
                        agent_xy = np.concatenate(agent_xy_parts, axis=0)
                        agent_xy = agent_xy - center_xy[None, :]
                        agent_rotation_deg, agent_flip_x, agent_flip_y, best_dx, best_dy = estimate_agent_transform(
                            agent_xy,
                            road_points,
                            candidate_degs=candidate_degs,
                            candidate_flips=candidate_flips,
                        )
                        mode_msg = "Auto-translate" if args.agent_translation_auto else "Auto-align"
                        print(
                            f"[INFO] {mode_msg}: Rot={agent_rotation_deg}, Flip={agent_flip_x}/{agent_flip_y}, Offset=({best_dx:.2f}, {best_dy:.2f})"
                        )
                else:
                    agent_rotation_deg = float(args.agent_rotation)
                    if args.agent_flip in ("x", "xy"):
                        agent_flip_x = True
                    if args.agent_flip in ("y", "xy"):
                        agent_flip_y = True

                agent_rotation_rad = math.radians(float(agent_rotation_deg))

                if args.drop_parked_vehicles and len(veh_df) > 0:
                    dropped_track_ids = _detect_parked_vehicle_track_ids(
                        veh_df,
                        road_points=road_points,
                        center_xy=center_xy,
                        rotation_rad=agent_rotation_rad,
                        flip_x=agent_flip_x,
                        flip_y=agent_flip_y,
                        dx=best_dx,
                        dy=best_dy,
                        max_speed_mps=float(args.drop_parked_max_speed_mps),
                        max_displacement_m=float(args.drop_parked_max_displacement_m),
                        max_path_length_m=float(args.drop_parked_max_path_length_m),
                        min_lane_dist_m=float(args.drop_parked_min_lane_dist_m),
                    )
                    if len(dropped_track_ids) > 0:
                        before_rows = len(veh_df)
                        before_tracks = int(veh_df["track_id"].nunique()) if "track_id" in veh_df.columns else 0
                        veh_df = veh_df[~veh_df["track_id"].isin(dropped_track_ids)].copy()
                        after_tracks = int(veh_df["track_id"].nunique()) if "track_id" in veh_df.columns else 0
                        print(
                            "[INFO] Dropped parked vehicle tracks:",
                            f"{len(dropped_track_ids)} tracks, {before_rows - len(veh_df)} rows",
                            f"(tracks {before_tracks} -> {after_tracks})",
                        )

                        if auto_transform:
                            agent_xy_parts = []
                            if len(veh_df) > 0:
                                agent_xy_parts.append(veh_df[["x", "y"]].to_numpy(dtype=np.float64, copy=True))
                            if len(ped_df) > 0:
                                agent_xy_parts.append(ped_df[["x", "y"]].to_numpy(dtype=np.float64, copy=True))
                            if len(agent_xy_parts) > 0:
                                agent_xy = np.concatenate(agent_xy_parts, axis=0)
                                agent_xy = agent_xy - center_xy[None, :]
                                (
                                    agent_rotation_deg,
                                    agent_flip_x,
                                    agent_flip_y,
                                    best_dx,
                                    best_dy,
                                ) = estimate_agent_transform(
                                    agent_xy,
                                    road_points,
                                    candidate_degs=candidate_degs,
                                    candidate_flips=candidate_flips,
                                )
                                agent_rotation_rad = math.radians(float(agent_rotation_deg))
                                mode_msg = "Auto-translate" if args.agent_translation_auto else "Auto-align"
                                print(
                                    f"[INFO] {mode_msg} (after parked drop):",
                                    f"Rot={agent_rotation_deg},",
                                    f"Flip={agent_flip_x}/{agent_flip_y},",
                                    f"Offset=({best_dx:.2f}, {best_dy:.2f})",
                                )

                tl_state_map: Dict[Tuple[int, int], str] = {}
                tl_df: Optional[pd.DataFrame] = None
                tl_wide_frame_col: Optional[str] = None
                tl_wide_ts_col: Optional[str] = None
                tl_wide_cols: List[Tuple[int, str]] = []
                tl_ts_values: Optional[np.ndarray] = None

                if args.include_traffic_lights:
                    tl_csv = maybe_find_tl_state_csv(rec_dir)
                    if tl_csv is not None:
                        tl_df = load_tl_states(tl_csv)
                        tl_state_map = get_tl_frame_mapping(tl_df)
                        tl_wide_frame_col, tl_wide_ts_col, tl_wide_cols = extract_sind_tl_wide_schema(tl_df)
                        if tl_wide_ts_col is not None:
                            try:
                                tl_ts_values = pd.to_numeric(tl_df[tl_wide_ts_col], errors="coerce").to_numpy(
                                    dtype=np.float64
                                )
                            except Exception:
                                tl_ts_values = None

                tl_polys_active = tl_polys_by_id
                tl_synth_used = False
                if (
                    args.include_traffic_lights
                    and args.synthesize_tl_when_missing
                    and len(tl_polys_active) == 0
                ):
                    synth_ids = sorted(
                        {
                            int(tid)
                            for tid in (
                                [int(t) for (t, _) in tl_wide_cols]
                                + [int(tid) for (_, tid) in tl_state_map.keys()]
                            )
                        }
                    )
                    if len(synth_ids) > 0:
                        tl_polys_active = synthesize_tl_polylines_from_lanes(
                            road_points_raw,
                            synth_ids,
                        )
                        tl_synth_used = len(tl_polys_active) > 0
                        if tl_synth_used:
                            print(
                                f"[INFO] Synthesized {len(tl_polys_active)} TL polylines for {city}/{rec} "
                                "(OSM TL geometry missing)."
                            )

                tl_lane_ids_by_id: Dict[int, List[int]] = {}
                if args.include_traffic_lights and len(tl_polys_active) > 0 and road_points.shape[0] > 0:
                    tl_polys_centered = {
                        int(tl_id): np.asarray(poly, dtype=np.float64) - center_xy[None, :]
                        for tl_id, poly in tl_polys_active.items()
                    }
                    if args.lane_crop_radius_m is not None:
                        tl_polys_centered = {
                            int(tl_id): poly
                            for tl_id, poly in tl_polys_centered.items()
                            if np.min(np.linalg.norm(poly[:, :2], axis=-1)) <= float(args.lane_crop_radius_m)
                        }
                    tl_lane_ids_by_id = infer_tl_lane_control_map(
                        road_points,
                        tl_polys_centered,
                        center_xy=np.zeros(2, dtype=np.float64),
                    )

                tl_dbg = None
                if args.debug_tl and args.include_traffic_lights:
                    tl_global["records"] += 1
                    has_osm = len(tl_polys_by_id) > 0
                    has_synth = len(tl_polys_active) > 0 and not has_osm
                    has_csv = len(tl_state_map) > 0
                    if has_osm:
                        tl_global["records_with_tl_osm"] += 1
                    if has_synth:
                        tl_global["records_with_tl_synth"] += 1
                    if has_csv:
                        tl_global["records_with_tl_csv"] += 1

                    tl_ids_osm = set(int(k) for k in tl_polys_active.keys())
                    tl_ids_csv = set(int(tl_id) for (_, tl_id) in tl_state_map.keys())
                    matched = tl_ids_osm.intersection(tl_ids_csv)

                    print("\n[TL-DEBUG] record=", f"{city}/{rec}")
                    print(
                        "[TL-DEBUG] tl_map=",
                        len(tl_ids_osm),
                        "tl_csv_ids=",
                        len(tl_ids_csv),
                        "matched=",
                        len(matched),
                        "mapped_tl=",
                        len(tl_lane_ids_by_id),
                        "source=",
                        ("synth" if tl_synth_used else "osm"),
                    )
                    print("[TL-DEBUG] tl_csv_path=", str(maybe_find_tl_state_csv(rec_dir)))

                    tl_dbg = {
                        "printed_frames": 0,
                        "frames_total": 0,
                        "frames_with_any": 0,
                        "labeled_lanes": 0,
                        "missing": 0,
                        "green": 0,
                        "red": 0,
                        "yellow": 0,
                    }

                frames = np.union1d(veh_df["frame_id"].unique(), ped_df["frame_id"].unique())
                frames = np.sort(frames.astype(int))
                frames = frames[:: max(1, int(args.stride))]
                frames = frames[: int(args.max_scenes_per_record)]

                frame_ts_map: Dict[int, float] = {}
                if "timestamp_ms" in veh_df.columns:
                    try:
                        tmp = veh_df[["frame_id", "timestamp_ms"]].drop_duplicates(subset=["frame_id"], keep="first")
                        frame_ts_map.update({int(r["frame_id"]): float(r["timestamp_ms"]) for _, r in tmp.iterrows()})
                    except Exception:
                        pass
                if "timestamp_ms" in ped_df.columns:
                    try:
                        tmp = ped_df[["frame_id", "timestamp_ms"]].drop_duplicates(subset=["frame_id"], keep="first")
                        for _, r in tmp.iterrows():
                            k = int(r["frame_id"])
                            if k not in frame_ts_map:
                                frame_ts_map[k] = float(r["timestamp_ms"])
                    except Exception:
                        pass

                use_tl_timestamp_matching = (
                    args.include_traffic_lights
                    and tl_df is not None
                    and tl_ts_values is not None
                    and tl_wide_ts_col is not None
                    and len(tl_wide_cols) > 0
                    and len(frame_ts_map) > 0
                )
                if tl_dbg is not None and args.include_traffic_lights:
                    print("[TL-DEBUG] tl_match_mode=", "timestamp" if use_tl_timestamp_matching else "frame_id")

                for frame_id in frames:
                    agent_states, agent_types = build_agents_at_frame(
                        veh_df, ped_df, int(frame_id), max_agents=int(args.max_agents)
                    )

                    if agent_states.shape[0] > 0:
                        agent_states[:, 0] -= center_xy[0]
                        agent_states[:, 1] -= center_xy[1]
                        apply_agent_transform_inplace(
                            agent_states,
                            rotation_rad=agent_rotation_rad,
                            flip_x=agent_flip_x,
                            flip_y=agent_flip_y,
                            dx=best_dx,
                            dy=best_dy,
                        )

                    if args.parked_to_shoulder and agent_states.shape[0] > 0:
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

                    road_points_frame = road_points
                    lane_types_frame = lane_types_base.copy()

                    if args.include_traffic_lights and len(tl_lane_ids_by_id) > 0:
                        missing_state = 0
                        n_green = 0
                        n_red = 0
                        n_yellow = 0
                        labeled_lane_ids = set()
                        lane_label_owner: Dict[int, str] = {}

                        tl_row = None
                        if use_tl_timestamp_matching:
                            ts = frame_ts_map.get(int(frame_id))
                            if ts is not None:
                                j = int(np.nanargmin(np.abs(tl_ts_values - float(ts))))
                                try:
                                    tl_row = tl_df.iloc[j]
                                except Exception:
                                    tl_row = None

                        for tl_id, lane_ids in tl_lane_ids_by_id.items():
                            lbl0 = None
                            if tl_row is not None:
                                col = None
                                for tid, cname in tl_wide_cols:
                                    if int(tid) == int(tl_id):
                                        col = cname
                                        break
                                if col is not None:
                                    lbl0 = tl_state_to_lane_type(tl_row[col])

                            if lbl0 is None and len(tl_state_map) > 0:
                                lbl0 = tl_state_map.get((int(frame_id), int(tl_id)))

                            if lbl0 is None:
                                missing_state += 1
                                continue
                            else:
                                lbl = lbl0

                            if lbl == "green_light":
                                n_green += 1
                            elif lbl == "red_light":
                                n_red += 1
                            elif lbl == "yellow_light":
                                n_yellow += 1

                            for lane_id in lane_ids:
                                if 0 <= int(lane_id) < lane_types_frame.shape[0]:
                                    lane_id = int(lane_id)
                                    if lane_id in lane_label_owner and lane_label_owner[lane_id] != lbl:
                                        print(
                                            f"[WARN] conflicting TL labels for lane {lane_id}: "
                                            f"{lane_label_owner[lane_id]} vs {lbl}"
                                        )
                                    lane_label_owner[lane_id] = lbl
                                    lane_types_frame[lane_id] = onehot_lane_type(lbl)
                                    labeled_lane_ids.add(lane_id)

                        if len(labeled_lane_ids) > 0 and tl_dbg is not None:
                            tl_dbg["frames_total"] += 1
                            tl_dbg["frames_with_any"] += 1
                            tl_dbg["labeled_lanes"] += int(len(labeled_lane_ids))
                            tl_dbg["missing"] += missing_state
                            tl_dbg["green"] += n_green
                            tl_dbg["red"] += n_red
                            tl_dbg["yellow"] += n_yellow

                            tl_global["frames"] += 1
                            tl_global["frames_with_any_labeled"] += 1
                            tl_global["labeled_lanes"] += int(len(labeled_lane_ids))
                            tl_global["missing_state_entries"] += int(missing_state)
                            tl_global["label_green"] += int(n_green)
                            tl_global["label_red"] += int(n_red)
                            tl_global["label_yellow"] += int(n_yellow)

                            if tl_dbg["printed_frames"] < int(args.debug_tl_max_frames):
                                print(
                                    "[TL-DEBUG] frame=",
                                    int(frame_id),
                                    "labeled_lanes=",
                                    int(len(labeled_lane_ids)),
                                    "green=",
                                    int(n_green),
                                    "red=",
                                    int(n_red),
                                    "yellow=",
                                    int(n_yellow),
                                    "missing_states=",
                                    int(missing_state),
                                )
                                tl_dbg["printed_frames"] += 1

                    L = int(road_points_frame.shape[0])
                    N = int(agent_states.shape[0])

                    sample = {
                        "idx": int(global_idx),
                        "city": str(city),
                        "record": str(rec),
                        "lg_type": int(0),
                        "scene_timestep": np.int64(frame_id),
                        "num_agents": int(N),
                        "num_lanes": int(L),
                        "road_points": road_points_frame.astype(np.float64),
                        "lane_types": lane_types_frame.astype(np.float64),
                        "agent_states": agent_states.astype(np.float64),
                        "agent_types": agent_types.astype(np.float64),
                        "edge_index_lane_to_lane": full_edge_index(L, L).to(torch.int64),
                        "edge_index_agent_to_agent": full_edge_index(N, N).to(torch.int64),
                        "edge_index_lane_to_agent": full_edge_index(L, N).to(torch.int64),
                        "road_connection_types": build_lane_lane_types(road_points_frame).astype(np.float64),
                    }

                    out_path = out_dir / f"sind_{global_idx:09d}.pkl"
                    cls = np.argmax(lane_types_frame, axis=1)
                    uniq, cnt = np.unique(cls, return_counts=True)
                    print(
                        f"[SAVE-CHECK] {city}/{rec} frame={int(frame_id)} "
                        f"class_counts={dict(zip(uniq.tolist(), cnt.tolist()))}"
                    )
                    with out_path.open("wb") as f:
                        pickle.dump(sample, f, protocol=pickle.HIGHEST_PROTOCOL)

                    global_idx += 1

                if tl_dbg is not None:
                    if tl_dbg["frames_with_any"] > 0:
                        tl_global["records_with_any_labeled"] += 1
                    print(
                        "[TL-DEBUG] record_summary frames_with_tl=",
                        int(tl_dbg["frames_with_any"]),
                        "/",
                        int(tl_dbg["frames_total"]),
                        "labeled_lanes_total=",
                        int(tl_dbg["labeled_lanes"]),
                        "green_total=",
                        int(tl_dbg["green"]),
                        "red_total=",
                        int(tl_dbg["red"]),
                        "yellow_total=",
                        int(tl_dbg["yellow"]),
                        "missing_total=",
                        int(tl_dbg["missing"]),
                    )

    if args.debug_tl and args.include_traffic_lights:
        print("\n[TL-DEBUG] GLOBAL SUMMARY")
        for k in [
            "records",
            "records_with_tl_osm",
            "records_with_tl_synth",
            "records_with_tl_csv",
            "records_with_any_labeled",
            "frames_with_any_labeled",
            "labeled_lanes",
            "label_green",
            "label_red",
            "label_yellow",
            "missing_state_entries",
        ]:
            print(f"[TL-DEBUG] {k}=", tl_global[k])


if __name__ == "__main__":
    main()
