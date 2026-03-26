#!/usr/bin/env python3

import argparse
import math
import pickle
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch


def _is_onehot_rows(x: np.ndarray, atol: float = 1e-6) -> bool:
    if x is None:
        return True
    if x.ndim != 2:
        return False
    if x.shape[1] == 0:
        return True
    s = x.sum(axis=1)
    return bool(np.all(np.isfinite(x)) and np.all(np.abs(s - 1.0) <= atol) and np.all((x >= -atol) & (x <= 1.0 + atol)))


def _print_arr(name: str, a: Optional[np.ndarray]) -> None:
    if a is None:
        print(f"{name}: None")
        return
    a = np.asarray(a)
    finite = np.isfinite(a).all()
    print(f"{name}: shape={tuple(a.shape)} dtype={a.dtype} finite={finite}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Smoke-test SiND preprocessing for one recording/frame.")
    ap.add_argument("--raw_latest", type=str, required=True, help="Path to sind_raw_latest")
    ap.add_argument("--city", type=str, required=True)
    ap.add_argument("--recording", type=str, required=True)
    ap.add_argument("--frame_id", type=int, default=None, help="If set, force this frame_id; else pick first sampled")
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--max_lanes", type=int, default=256)
    ap.add_argument("--max_agents", type=int, default=64)
    ap.add_argument("--max_dist", type=float, default=120.0)
    ap.add_argument("--center_mode", type=str, default="intersection", choices=["intersection", "map_mean", "none"])
    ap.add_argument("--intersection_bin_size_m", type=float, default=3.0)
    ap.add_argument("--intersection_min_count", type=int, default=6)
    ap.add_argument("--lane_crop_radius_m", type=float, default=None)
    ap.add_argument("--include_traffic_lights", action="store_true")
    ap.add_argument("--dump_pkl", type=str, default=None, help="If set, write the produced sample to this path")

    args = ap.parse_args()

    from data_processing.sind.preprocess_sind_dataset import (
        _extract_sind_tl_wide_schema,
        _get_tl_frame_mapping,
        _load_tl_states,
        _maybe_find_tl_state_csv,
        _tl_state_to_lane_type,
        build_agents_at_frame,
        build_lane_lane_types,
        crop_lanes_by_radius,
        estimate_intersection_center,
        full_edge_index,
        onehot3,
        parse_lanelet_osm,
        read_tracks,
    )

    raw_latest = Path(args.raw_latest)
    rec_dir = raw_latest / args.city / args.recording
    if not rec_dir.exists():
        raise FileNotFoundError(f"Recording dir not found: {rec_dir}")

    veh_path = rec_dir / "Veh_smoothed_tracks.csv"
    ped_path = rec_dir / "Ped_smoothed_tracks.csv"
    if not veh_path.exists() or not ped_path.exists():
        raise FileNotFoundError(f"Missing tracks CSVs under {rec_dir}")

    # 1) Load tracks
    print("[1/6] read_tracks")
    veh_df = read_tracks(veh_path, has_leading_index_col=True)
    ped_df = read_tracks(ped_path, has_leading_index_col=False)
    print("veh_df:", veh_df.shape, "columns:", list(veh_df.columns)[:10])
    print("ped_df:", ped_df.shape, "columns:", list(ped_df.columns)[:10])

    # 2) Parse map
    print("[2/6] parse_lanelet_osm")
    osm_candidates = list((raw_latest / args.city).glob("*.osm"))
    if len(osm_candidates) == 0:
        raise FileNotFoundError(f"No .osm found under {raw_latest / args.city}")
    osm_path = osm_candidates[0]
    road_points_raw, lane_types_base, tl_polys_by_id = parse_lanelet_osm(osm_path, max_lanes=args.max_lanes)
    _print_arr("road_points_raw", road_points_raw)
    _print_arr("lane_types_base", lane_types_base)
    print("tl_polys_by_id:", len(tl_polys_by_id))

    # 3) Choose center
    print("[3/6] choose center")
    map_mean_center = road_points_raw.reshape(-1, 2).mean(axis=0) if road_points_raw.size > 0 else np.zeros(2)
    if args.center_mode == "none":
        center_xy = np.zeros(2, dtype=np.float64)
    elif args.center_mode == "map_mean":
        center_xy = np.asarray(map_mean_center, dtype=np.float64)
    else:
        ref_xy = None
        try:
            ref_candidates = []
            if len(veh_df) > 0:
                ref_candidates.append(np.array([float(veh_df["x"].mean()), float(veh_df["y"].mean())], dtype=np.float64))
            if len(ped_df) > 0:
                ref_candidates.append(np.array([float(ped_df["x"].mean()), float(ped_df["y"].mean())], dtype=np.float64))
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
    print("center_xy:", center_xy)

    # 4) Center + crop lanes
    print("[4/6] center + crop lanes")
    road_points = road_points_raw - center_xy[None, None, :]
    road_points, lane_types_base = crop_lanes_by_radius(
        road_points,
        lane_types_base,
        radius_m=args.lane_crop_radius_m,
        max_lanes=args.max_lanes,
    )
    _print_arr("road_points", road_points)
    _print_arr("lane_types_base", lane_types_base)
    if lane_types_base is not None:
        print("lane_types_base onehot:", _is_onehot_rows(lane_types_base))

    # 5) Pick a frame and build agents
    print("[5/6] build_agents_at_frame")
    frames = np.union1d(veh_df["frame_id"].unique(), ped_df["frame_id"].unique())
    frames = np.sort(frames.astype(int))
    frames = frames[:: max(1, int(args.stride))]
    if frames.size == 0:
        raise RuntimeError("No frames found in tracks")
    frame_id = int(args.frame_id) if args.frame_id is not None else int(frames[0])

    agent_states, agent_types = build_agents_at_frame(
        veh_df,
        ped_df,
        int(frame_id),
        max_agents=args.max_agents,
        max_dist=float(args.max_dist),
    )
    if agent_states is None or agent_types is None:
        raise RuntimeError(f"No agents returned at frame_id={frame_id}")

    # Shift agents by map center (same as preprocess)
    if agent_states.shape[0] > 0:
        agent_states = agent_states.copy()
        agent_states[:, 0] -= center_xy[0]
        agent_states[:, 1] -= center_xy[1]

    _print_arr("agent_states", agent_states)
    _print_arr("agent_types", agent_types)
    print("agent_types onehot:", _is_onehot_rows(agent_types))

    # 6) Optionally append TL polylines for that frame
    print("[6/6] traffic lights")
    road_points_frame = road_points
    lane_types_frame = lane_types_base

    if args.include_traffic_lights and len(tl_polys_by_id) > 0:
        tl_state_map: Dict[Tuple[int, int], str] = {}
        tl_df = None
        tl_wide_frame_col, tl_wide_ts_col, tl_wide_cols = None, None, []
        tl_ts_values = None

        tl_csv = _maybe_find_tl_state_csv(rec_dir)
        print("tl_csv:", tl_csv)
        if tl_csv is not None:
            tl_df = _load_tl_states(tl_csv)
            tl_state_map = _get_tl_frame_mapping(tl_df)
            tl_wide_frame_col, tl_wide_ts_col, tl_wide_cols = _extract_sind_tl_wide_schema(tl_df)
            if tl_wide_ts_col is not None:
                try:
                    import pandas as pd

                    tl_ts_values = pd.to_numeric(tl_df[tl_wide_ts_col], errors="coerce").to_numpy(dtype=np.float64)
                except Exception:
                    tl_ts_values = None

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
            tl_df is not None
            and tl_ts_values is not None
            and tl_wide_ts_col is not None
            and len(tl_wide_cols) > 0
            and len(frame_ts_map) > 0
        )
        print("tl_match_mode:", "timestamp" if use_tl_timestamp_matching else "frame_id")

        tl_row = None
        if use_tl_timestamp_matching:
            ts = frame_ts_map.get(int(frame_id))
            if ts is not None:
                j = int(np.nanargmin(np.abs(tl_ts_values - float(ts))))
                try:
                    tl_row = tl_df.iloc[j]
                except Exception:
                    tl_row = None

        tl_polys: List[np.ndarray] = []
        tl_types: List[np.ndarray] = []
        missing_state = 0
        n_green = 0
        n_red = 0

        for tl_id, poly in tl_polys_by_id.items():
            lbl0 = None
            if tl_row is not None:
                col = None
                for tid, cname in tl_wide_cols:
                    if int(tid) == int(tl_id):
                        col = cname
                        break
                if col is not None:
                    lbl0 = _tl_state_to_lane_type(tl_row[col])
            if lbl0 is None and len(tl_state_map) > 0:
                lbl0 = tl_state_map.get((int(frame_id), int(tl_id)))
            if lbl0 is None:
                missing_state += 1
                lbl = "red_light"
            else:
                lbl = lbl0
            if lbl == "green_light":
                n_green += 1
            elif lbl == "red_light":
                n_red += 1
            tl_polys.append(poly)
            tl_types.append(onehot3(lbl))

        print("tl_count:", len(tl_polys), "green:", n_green, "red:", n_red, "missing_state:", missing_state)

        if len(tl_polys) > 0:
            tl_polys_np = np.stack(tl_polys, axis=0).astype(np.float64)
            tl_types_np = np.stack(tl_types, axis=0).astype(np.float64)
            tl_polys_np = tl_polys_np - center_xy[None, None, :]

            if args.lane_crop_radius_m is not None:
                tl_polys_np, tl_types_np = crop_lanes_by_radius(
                    tl_polys_np,
                    tl_types_np,
                    radius_m=args.lane_crop_radius_m,
                    max_lanes=None,
                )

            if tl_polys_np.shape[0] > 0:
                road_points_frame = np.concatenate([road_points, tl_polys_np], axis=0)
                lane_types_frame = np.concatenate([lane_types_base, tl_types_np], axis=0)

    _print_arr("road_points_frame", road_points_frame)
    _print_arr("lane_types_frame", lane_types_frame)
    if lane_types_frame is not None:
        print("lane_types_frame onehot:", _is_onehot_rows(lane_types_frame))

    L = int(road_points_frame.shape[0])
    N = int(agent_states.shape[0])
    sample = {
        "idx": int(0),
        "lg_type": int(0),
        "scene_timestep": np.int64(frame_id),
        "num_agents": int(N),
        "num_lanes": int(L),
        "road_points": road_points_frame.astype(np.float64),
        "lane_types": lane_types_frame.astype(np.float64) if lane_types_frame is not None else None,
        "agent_states": agent_states.astype(np.float64),
        "agent_types": agent_types.astype(np.float64),
        "edge_index_lane_to_lane": full_edge_index(L, L).to(torch.int64),
        "edge_index_agent_to_agent": full_edge_index(N, N).to(torch.int64),
        "edge_index_lane_to_agent": full_edge_index(L, N).to(torch.int64),
        "road_connection_types": build_lane_lane_types(road_points_frame).astype(np.float64),
    }

    if args.dump_pkl is not None:
        out_path = Path(args.dump_pkl)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("wb") as f:
            pickle.dump(sample, f, protocol=pickle.HIGHEST_PROTOCOL)
        print("wrote:", out_path)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
