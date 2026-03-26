from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# Import helper to resample geometry
from .geometry import resample_polyline


def extract_tl_polylines_by_id(
    root,
    ways: Dict[int, np.ndarray],
    way_tags_by_id: Dict[int, Dict[str, str]],
    nodes: Dict[int, Tuple[float, float]],
) -> Dict[int, np.ndarray]:
    """Extract traffic-light geometry from a Lanelet2 OSM XML root.

    Returns dict: traffic_light_id -> (20,2) polyline in meters.
    """
    tl_polylines_by_id: Dict[int, np.ndarray] = {}

    # 1. Method A: Relations (regulatory_element)
    for rel in root.findall("relation"):
        tags = {t.attrib.get("k"): t.attrib.get("v") for t in rel.findall("tag")}
        if tags.get("type") != "regulatory_element" or tags.get("subtype") != "traffic_light":
            continue

        try:
            tl_id = int(rel.attrib.get("id"))
        except Exception:
            continue

        poly = None
        member_way_ids: List[int] = []
        member_node_ids: List[int] = []
        
        for m in rel.findall("member"):
            mtype = m.attrib.get("type")
            ref = m.attrib.get("ref")
            if ref is None: continue
            
            try:
                ref_i = int(ref)
            except Exception:
                continue
                
            if mtype == "way":
                member_way_ids.append(ref_i)
            elif mtype == "node":
                member_node_ids.append(ref_i)

        # Try to build polyline from member ways
        for wid in member_way_ids:
            pts = ways.get(wid)
            if pts is not None and len(pts) >= 2:
                poly = resample_polyline(pts, 20)
                break

        # Fallback: Try to build polyline from member nodes
        if poly is None and len(member_node_ids) > 0:
            pts_list = [nodes[nid] for nid in member_node_ids if nid in nodes]
            if len(pts_list) >= 2:
                poly = resample_polyline(np.array(pts_list, dtype=np.float64), 20)

        if poly is not None:
            tl_polylines_by_id[int(tl_id)] = poly

    # 2. Method B: Tagged Ways (Common in SiND maps)
    # This block MUST be outside the relation loop!
    for wid, tags in way_tags_by_id.items():
        # Check if this way is tagged as a traffic light
        if (tags.get("type") or "").lower() != "traffic_light":
            continue
            
        pts = ways.get(wid)
        if pts is None or len(pts) < 2:
            continue
            
        poly = resample_polyline(pts, 20)
        tl_id = None
        
        # Try to extract numeric ID from name string (e.g. "Traffic light 5")
        name = tags.get("name")
        if isinstance(name, str):
            s = name.strip().lower()
            if "traffic light" in s:
                # robust extraction of last integer
                parts = [p for p in s.replace("_", " ").split(" ") if p.isdigit()]
                if parts:
                    try:
                        tl_id = int(parts[-1])
                    except Exception:
                        pass
        
        # Fallback: use OSM Way ID
        if tl_id is None:
            tl_id = int(wid)
            
        tl_polylines_by_id[int(tl_id)] = poly

    # 3. Post-Processing: ID Normalization
    # Prefer small numeric IDs (1-64) if present, as they likely match the CSV.
    small_ids = [k for k in tl_polylines_by_id.keys() if 1 <= int(k) <= 64]
    
    if len(small_ids) > 0:
        # Filter to keep only the small IDs
        tl_polylines_by_id = {int(k): tl_polylines_by_id[int(k)] for k in sorted(set(small_ids))}
    else:
        # If we have TLs but no small IDs, re-index them deterministically to 1..K
        if len(tl_polylines_by_id) > 0:
            ordered = sorted((int(k), v) for k, v in tl_polylines_by_id.items())
            tl_polylines_by_id = {i + 1: poly for i, (_, poly) in enumerate(ordered)}

    return tl_polylines_by_id


def maybe_find_tl_state_csv(rec_dir: Path) -> Optional[Path]:
    patterns = [
        "*Traffic*Light*.csv",
        "*traffic*light*.csv",
        "*signal*.csv",
        "*Signal*.csv",
    ]
    for pat in patterns:
        cands = sorted(rec_dir.glob(pat))
        if len(cands) > 0:
            return cands[0]
    return None


def load_tl_states(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Drop "Unnamed: X" columns
    for c in list(df.columns):
        if str(c).startswith("Unnamed"):
            df = df.drop(columns=[c])
    return df


def extract_sind_tl_wide_schema(df: pd.DataFrame) -> Tuple[Optional[str], Optional[str], List[Tuple[int, str]]]:
    """Extract schema for SiND wide TrafficLight CSVs."""
    cols_lc = {str(c).strip().lower(): str(c) for c in df.columns}
    
    # Flexible column matching
    frame_col = next((cols_lc[k] for k in ["rawframeid", "frame_id", "frame", "frameid"] if k in cols_lc), None)
    ts_col = next((cols_lc[k] for k in ["timestamp(ms)", "timestamp_ms", "timestamp"] if k in cols_lc), None)

    vehicle_cols: List[Tuple[int, str]] = []
    pedestrian_cols: List[Tuple[int, str]] = []
    other_cols: List[Tuple[int, str]] = []

    for c in df.columns:
        cl = str(c).strip().lower()
        if "traffic light" not in cl:
            continue
            
        # Extract numeric ID from column name
        parts = [p for p in cl.replace("_", " ").split(" ") if p.isdigit()]
        if not parts:
            continue
        tl_id = int(parts[-1])

        pair = (tl_id, str(c))
        if "vehicle" in cl:
            vehicle_cols.append(pair)
        elif "pedestrian" in cl:
            pedestrian_cols.append(pair)
        else:
            other_cols.append(pair)

    # Prefer Vehicle TLs, then fallback to others
    tl_cols = vehicle_cols if len(vehicle_cols) > 0 else (other_cols if len(other_cols) > 0 else pedestrian_cols)
    tl_cols.sort(key=lambda x: x[0])
    
    return frame_col, ts_col, tl_cols


def tl_state_to_lane_type(val: Any) -> Optional[str]:
    """Map CSV values to lane-state labels used by the SiND lane graph."""
    if val is None:
        return None
    
    # Handle NaN floats
    if isinstance(val, float) and np.isnan(val):
        return None
        
    # Handle Strings
    if isinstance(val, str):
        s = val.strip().lower()
        if "green" in s or s == "g":
            return "green_light"
        if "yellow" in s or "amber" in s or s == "y":
            return "yellow_light"
        if "red" in s or s == "r":
            return "red_light"
        return None

    # SiND wide CSVs use 0=red, 1=green, 3=yellow. We conservatively map 2 to red.
    try:
        n = int(val)
        if n == 1:
            return "green_light"
        if n == 3:
            return "yellow_light"
        if n in (0, 2):
            return "red_light"
    except Exception:
        pass
        
    return None


def get_tl_frame_mapping(df: pd.DataFrame) -> Dict[Tuple[int, int], str]:
    """Create mapping (frame_id, tl_id) -> lane_type."""
    
    # Try wide schema first
    frame_col, _, tl_cols = extract_sind_tl_wide_schema(df)
    
    if frame_col and tl_cols:
        mapping = {}
        for _, row in df.iterrows():
            try:
                fid = int(row[frame_col])
                for tl_id, col_name in tl_cols:
                    state = tl_state_to_lane_type(row[col_name])
                    if state:
                        mapping[(fid, tl_id)] = state
            except Exception:
                continue
        return mapping

    # Fallback to long format (row-based)
    cols_lc = {str(c).strip().lower(): c for c in df.columns}
    # Check for required frame column again just in case
    frame_col = next((cols_lc[k] for k in ["rawframeid", "frame_id", "frame", "frameid"] if k in cols_lc), None)
    
    id_col = next((cols_lc[k] for k in ["tl_id", "traffic_light_id", "id"] if k in cols_lc), None)
    state_col = next((cols_lc[k] for k in ["state", "status", "color"] if k in cols_lc), None)
    
    if frame_col and id_col and state_col:
        mapping = {}
        for _, row in df.iterrows():
            try:
                fid = int(row[frame_col])
                tid = int(row[id_col])
                state = tl_state_to_lane_type(row[state_col])
                if state:
                    mapping[(fid, tid)] = state
            except Exception:
                continue
        return mapping
        
    return {}


def _lane_center_from_endpoints(road_points: np.ndarray) -> np.ndarray:
    """Estimate intersection center from lane endpoints."""
    rp = np.asarray(road_points, dtype=np.float64)
    if rp.ndim != 3 or rp.shape[0] == 0 or rp.shape[-1] < 2:
        return np.zeros((2,), dtype=np.float64)
    endpoints = np.concatenate([rp[:, 0, :2], rp[:, -1, :2]], axis=0)
    endpoints = endpoints[np.isfinite(endpoints).all(axis=1)]
    if endpoints.size == 0:
        return np.zeros((2,), dtype=np.float64)
    return np.median(endpoints, axis=0).astype(np.float64)


def _build_stopline_polyline(
    stop_xy: np.ndarray,
    lane_tangent_xy: np.ndarray,
    length_m: float = 8.0,
    n: int = 20,
) -> np.ndarray:
    """Build a short segment perpendicular to lane direction."""
    stop_xy = np.asarray(stop_xy, dtype=np.float64).reshape(2)
    t = np.asarray(lane_tangent_xy, dtype=np.float64).reshape(2)
    tn = float(np.linalg.norm(t))
    if not np.isfinite(tn) or tn < 1e-9:
        return np.repeat(stop_xy[None, :], int(n), axis=0)
    t = t / tn
    # Perpendicular direction to the lane tangent
    nvec = np.array([-t[1], t[0]], dtype=np.float64)
    half = 0.5 * float(length_m)
    p0 = stop_xy - half * nvec
    p1 = stop_xy + half * nvec
    return resample_polyline(np.stack([p0, p1], axis=0), int(n))


def synthesize_tl_polylines_from_lanes(
    road_points: np.ndarray,
    tl_ids: Sequence[int],
    *,
    center_xy: Optional[np.ndarray] = None,
    min_near_dist_m: float = 2.0,
    max_near_dist_m: float = 20.0,
    stopline_shift_m: float = 2.0,
    lateral_offset_m: float = 1.5,
    stopline_length_m: float = 8.0,
    dedupe_radius_m: float = 4.0,
    n_points: int = 20,
) -> Dict[int, np.ndarray]:
    """Synthesize TL polylines when OSM has no explicit traffic-light geometry.

    The generated geometry is heuristic and intended as a fallback only.
    """
    ids = sorted({int(x) for x in tl_ids})
    if len(ids) == 0:
        return {}

    rp = np.asarray(road_points, dtype=np.float64)
    if rp.ndim != 3 or rp.shape[0] == 0 or rp.shape[-1] < 2:
        return {}

    if center_xy is None:
        center = _lane_center_from_endpoints(rp)
    else:
        center = np.asarray(center_xy, dtype=np.float64).reshape(2)

    candidates: List[Tuple[np.ndarray, np.ndarray, float, float]] = []
    # (stop_xy, polyline, angle, radius)
    for i in range(rp.shape[0]):
        lane = rp[i, :, :2]
        finite = np.isfinite(lane).all(axis=1)
        lane = lane[finite]
        if lane.shape[0] < 2:
            continue

        start = lane[0]
        end = lane[-1]
        d_start = float(np.linalg.norm(start - center))
        d_end = float(np.linalg.norm(end - center))

        if d_start <= d_end:
            near = start
            far = end
        else:
            near = end
            far = start

        near_d = float(np.linalg.norm(near - center))
        if near_d < float(min_near_dist_m) or near_d > float(max_near_dist_m):
            continue

        t = far - near
        tn = float(np.linalg.norm(t))
        if not np.isfinite(tn) or tn < 1.0:
            continue
        t = t / tn

        # Start from a point slightly outside the intersection along the lane.
        stop_center = near + t * float(stopline_shift_m)

        # Move laterally to the lane's outside side (heuristic): choose the normal
        # that increases radial distance from the intersection center.
        nvec = np.array([-t[1], t[0]], dtype=np.float64)
        p_a = stop_center + nvec * float(lateral_offset_m)
        p_b = stop_center - nvec * float(lateral_offset_m)
        if float(np.linalg.norm(p_a - center)) >= float(np.linalg.norm(p_b - center)):
            stop_xy = p_a
        else:
            stop_xy = p_b

        poly = _build_stopline_polyline(
            stop_xy,
            t,
            length_m=float(stopline_length_m),
            n=int(n_points),
        )
        angle = float(math.atan2(stop_xy[1] - center[1], stop_xy[0] - center[0]))
        radius = float(np.linalg.norm(stop_xy - center))
        candidates.append((stop_xy, poly, angle, radius))

    if len(candidates) == 0:
        candidates = []
        n_ids = len(ids)
        r = 12.0
        for k in range(n_ids):
            ang = (2.0 * math.pi * float(k)) / float(max(1, n_ids))
            stop_xy = center + r * np.array([math.cos(ang), math.sin(ang)], dtype=np.float64)
            t = np.array([math.cos(ang), math.sin(ang)], dtype=np.float64)
            poly = _build_stopline_polyline(stop_xy, t, length_m=float(stopline_length_m), n=int(n_points))
            candidates.append((stop_xy, poly, ang, r))

    # Dedupe nearby candidates and keep the one closer to the center.
    deduped: List[Tuple[np.ndarray, np.ndarray, float, float]] = []
    for cand in sorted(candidates, key=lambda x: x[3]):
        xy = cand[0]
        if any(float(np.linalg.norm(xy - old[0])) < float(dedupe_radius_m) for old in deduped):
            continue
        deduped.append(cand)

    candidates = sorted(deduped if len(deduped) > 0 else candidates, key=lambda x: x[2])

    # Match requested TL IDs to candidates by deterministic angular order.
    out: Dict[int, np.ndarray] = {}
    n_ids = len(ids)
    n_c = len(candidates)
    if n_c >= n_ids:
        pick = np.linspace(0, n_c - 1, n_ids, dtype=np.int64)
        selected = [candidates[int(i)] for i in pick]
    else:
        selected = list(candidates)
        center_r = 12.0
        for k in range(n_ids - n_c):
            ang = (2.0 * math.pi * float(k + n_c)) / float(max(1, n_ids))
            stop_xy = center + center_r * np.array([math.cos(ang), math.sin(ang)], dtype=np.float64)
            t = np.array([math.cos(ang), math.sin(ang)], dtype=np.float64)
            poly = _build_stopline_polyline(stop_xy, t, length_m=float(stopline_length_m), n=int(n_points))
            selected.append((stop_xy, poly, ang, center_r))

    for tl_id, (_, poly, _, _) in zip(ids, selected):
        out[int(tl_id)] = np.asarray(poly, dtype=np.float64)

    return out


def infer_tl_lane_control_map(
    road_points: np.ndarray,
    tl_polylines_by_id: Dict[int, np.ndarray],
    *,
    center_xy: Optional[np.ndarray] = None,
    max_control_dist_m: float = 12.0,
    max_lanes_per_tl: int = 4,
    lane_group_slack_m: float = 3.5,
    max_tangent_stopline_dot: float = 0.55,
) -> Dict[int, List[int]]:
    """Infer which drivable lanes are controlled by each traffic light.

    This is a pragmatic geometric heuristic for SiND-style intersections:
    for each TL stopline, we look for lane endpoints nearest the intersection
    center, keep lanes whose near-end tangent is roughly perpendicular to the
    stopline, and assign the closest small group of adjacent lanes.
    """
    rp = np.asarray(road_points, dtype=np.float64)
    if rp.ndim != 3 or rp.shape[0] == 0 or rp.shape[-1] < 2:
        return {}
    if not tl_polylines_by_id:
        return {}

    if center_xy is None:
        center = _lane_center_from_endpoints(rp)
    else:
        center = np.asarray(center_xy, dtype=np.float64).reshape(2)

    lane_meta: List[Tuple[int, np.ndarray, np.ndarray, float]] = []
    for lane_idx in range(rp.shape[0]):
        lane = rp[lane_idx, :, :2]
        finite = np.isfinite(lane).all(axis=1)
        lane = lane[finite]
        if lane.shape[0] < 2:
            continue

        d_start = float(np.linalg.norm(lane[0] - center))
        d_end = float(np.linalg.norm(lane[-1] - center))
        if d_start <= d_end:
            near_xy = lane[0]
            tangent = lane[1] - lane[0]
        else:
            near_xy = lane[-1]
            tangent = lane[-1] - lane[-2]

        tn = float(np.linalg.norm(tangent))
        if not np.isfinite(tn) or tn < 1e-9:
            continue
        tangent = tangent / tn
        lane_meta.append((lane_idx, near_xy.astype(np.float64), tangent.astype(np.float64), min(d_start, d_end)))

    if len(lane_meta) == 0:
        return {}

    out: Dict[int, List[int]] = {}
    for tl_id, poly in tl_polylines_by_id.items():
        tl = np.asarray(poly, dtype=np.float64)
        if tl.ndim != 2 or tl.shape[0] < 2 or tl.shape[1] < 2:
            continue
        finite = np.isfinite(tl).all(axis=1)
        tl = tl[finite]
        if tl.shape[0] < 2:
            continue

        tl_mid = np.mean(tl, axis=0)
        tl_dir = tl[-1] - tl[0]
        tl_norm = float(np.linalg.norm(tl_dir))
        if not np.isfinite(tl_norm) or tl_norm < 1e-9:
            continue
        tl_dir = tl_dir / tl_norm

        candidates: List[Tuple[float, float, int]] = []
        for lane_idx, near_xy, tangent, _ in lane_meta:
            dist = float(np.linalg.norm(near_xy - tl_mid))
            if dist > float(max_control_dist_m):
                continue

            # Stopline should be roughly perpendicular to the lane tangent.
            orientation = abs(float(np.dot(tangent, tl_dir)))
            if orientation > float(max_tangent_stopline_dot):
                continue

            score = dist + 3.0 * orientation
            candidates.append((score, dist, lane_idx))

        if len(candidates) == 0:
            continue

        candidates.sort(key=lambda x: x[0])
        best_dist = float(candidates[0][1])
        chosen: List[int] = []
        for _, dist, lane_idx in candidates:
            if len(chosen) >= int(max_lanes_per_tl):
                break
            if dist > best_dist + float(lane_group_slack_m):
                break
            chosen.append(int(lane_idx))

        if chosen:
            out[int(tl_id)] = chosen

    return out
