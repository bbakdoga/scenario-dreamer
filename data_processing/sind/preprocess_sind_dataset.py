import argparse
import pickle
import math
from pathlib import Path
from typing import Dict, Optional, Tuple
import numpy as np
import pandas as pd
import torch
import xml.etree.ElementTree as ET
from typing import List

# NOTE: This module is kept for backward compatibility.
# The actual implementation now lives in:
#   - data_processing/sind/geometry.py
#   - data_processing/sind/io_utils.py
#   - data_processing/sind/features.py
#   - data_processing/sind/traffic_light.py
#   - data_processing/sind/preprocess.py

from .geometry import (
    apply_agent_transform_inplace,
    crop_lanes_by_radius,
    estimate_agent_transform as _estimate_agent_transform,
    estimate_intersection_center,
    resample_polyline,
)
from .io_utils import parse_lanelet_osm, read_tracks
from .features import (
    LANE_CONN_WAYMO,
    LANE_TYPE,
    build_agents_at_frame,
    build_lane_lane_types,
    full_edge_index,
    onehot3,
    onehot6_waymo,
)
from .traffic_light import (
    extract_sind_tl_wide_schema as _extract_sind_tl_wide_schema,
    get_tl_frame_mapping as _get_tl_frame_mapping,
    load_tl_states as _load_tl_states,
    maybe_find_tl_state_csv as _maybe_find_tl_state_csv,
    tl_state_to_lane_type as _tl_state_to_lane_type,
)

# IMPORTANT: Match cfgs.config.LANE_CONNECTION_TYPES_WAYMO ordering.
# defines a 6-way one-hot for lane-lane relationships:
LANE_CONN_WAYMO = {
    "none": 0, # relation unknown
    "pred": 1, 
    "succ": 2,
    
    "left": 3,
    "right": 4,
    "self": 5,
}
# defines a 3-way one-hot for lane types:
LANE_TYPE = {
    "lane": 0,
    "green_light": 1,
    "red_light": 2,
}

'''
@inputs: road points, ref_xc point if the map contains multiple intersections, it will pick the one closest to the ganets
@inputs: bin_size_m is a grid cell size in meters for clustering, min_count is the minimum number of endpoints in a grid cell to consider for candiate
@return None
Find the intersection center in a map by looking for where many lane enpoints bunch up.
It gives each recording (or each sample) a “canonical origin” near the junction.
That reduces translation variance and makes “center of the image = center of intersection” true most of the time.
It also makes lane cropping around origin meaningful.

'''
def estimate_intersection_center(
    road_points: np.ndarray,
    ref_xy: Optional[np.ndarray] = None,
    bin_size_m: float = 3.0,
    min_count: int = 6,
) -> Optional[np.ndarray]:
    """Heuristically estimate an intersection center from lane endpoint clusters.

    We cluster all lane start/end points by a coarse XY grid (bin_size_m) and take
    the densest bins as intersection candidates. If ref_xy is provided, we return
    the candidate closest to ref_xy (helps pick the right intersection within a city).

    Returns a (2,) float64 center in the same coordinate frame as road_points.
    """
    if road_points is None or road_points.size == 0:
        return None

    starts = road_points[:, 0, :] # first point of each lane pollyline
    ends = road_points[:, -1, :]
    endpoints = np.concatenate([starts, ends], axis=0).astype(np.float64) # combined
    if endpoints.shape[0] == 0:
        return None
    # Validation
    bin_size_m = float(bin_size_m)
    if bin_size_m <= 0:
        return None

    # Quantize to a coarse grid.
    # Using to see which grid cell contains the most lane endpoints? 
    # Densest cell is assumed to be the intersection center.
    qx = np.floor(endpoints[:, 0] / bin_size_m).astype(np.int64)
    qy = np.floor(endpoints[:, 1] / bin_size_m).astype(np.int64)
    keys = np.stack([qx, qy], axis=1)

    # Count endpoints per bin.
    uniq, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)

    # Candidate bins are those with enough endpoints.
    cand_bins = np.where(counts >= int(min_count))[0]
    if cand_bins.size == 0:
        # Fallback: take the top-1 densest bin if nothing meets threshold.
        cand_bins = np.array([int(np.argmax(counts))], dtype=np.int64)

    # Compute a center point per candidate bin
    cand_centers = []
    for b in cand_bins:
        pts = endpoints[inv == b]
        if pts.size == 0:
            continue
        cand_centers.append(pts.mean(axis=0))

    if len(cand_centers) == 0:
        return None
    # Select the best
    cand_centers = np.stack(cand_centers, axis=0)
    if ref_xy is None:
        # Pick the densest bin's center.
        b0 = int(cand_bins[np.argmax(counts[cand_bins])])
        return endpoints[inv == b0].mean(axis=0)

    ref_xy = np.asarray(ref_xy, dtype=np.float64).reshape(2)
    d = np.linalg.norm(cand_centers - ref_xy[None, :], axis=1)
    return cand_centers[int(np.argmin(d))]


'''
Converts lane to lane relationship lavel into a fixed length 6D one-hot vector to matfh Waymo ordering
returns one hot vector
'''
def onehot6_waymo(label: str) -> np.ndarray:
    v = np.zeros(6, dtype=np.float64)
    v[LANE_CONN_WAYMO[label]] = 1.0
    return v

'''
Conversion for traffic light polyline types
'''
def onehot3(label: str) -> np.ndarray:
    v = np.zeros(3, dtype=np.float64)
    v[LANE_TYPE[label]] = 1.0
    return v

#  takes a polyline pts of shape (M,2) and returns exactly (n,2) 
# points using arc-length interpolation.
def resample_polyline(pts: np.ndarray, n: int = 20) -> np.ndarray:
    """pts: (M,2) -> (n,2) by arc-length interpolation."""
    if len(pts) == 0:
        return np.zeros((n, 2), dtype=np.float64)
    if len(pts) == 1:
        return np.repeat(pts.astype(np.float64), n, axis=0)

    pts = pts.astype(np.float64)
    
    # Computing segment lengths and cumulative arc-lenngth
    seg = np.linalg.norm(pts[1:] - pts[:-1], axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = s[-1]
    if total < 1e-6:
        return np.repeat(pts[:1], n, axis=0)

    t = np.linspace(0.0, total, n)
    out = np.zeros((n, 2), dtype=np.float64)
    j = 0
    for i, ti in enumerate(t):
        while j < len(s) - 2 and s[j + 1] < ti:
            j += 1
        s0, s1 = s[j], s[j + 1]
        p0, p1 = pts[j], pts[j + 1]
        alpha = 0.0 if (s1 - s0) < 1e-9 else (ti - s0) / (s1 - s0)
        out[i] = (1 - alpha) * p0 + alpha * p1
    return out

#  map loader for Lanelet2 .osm files
# Convert lat/lon → local meters
# Build lane centerlines
# Best-effort) extract traffic light polylines
# Extract traffic-light geometry from the Lanelet2 map (.osm)
'''
Outputs:
    road_points: shape (L, 20, 2) float64
    L lane polylines, each resampled to 20 points in 2D (meters).
    lane_types: shape (L, 3) float64
    one-hot per lane polyline; in this function all base lanes are "lane" (traffic lights are returned separately).
    tl_polylines_by_id: dict traffic_light_id -> (20,2) float64
    extracted TL polylines, resampled to 20 points.
'''
def parse_lanelet_osm(osm_path: Path, max_lanes: int = 256):
    # Parse XML + compute a local projection origin
    tree = ET.parse(osm_path)
    root = tree.getroot()
 
    # nodes: id -> (x,y) in meters (local projection)
    # First collect lat/lon
    latlons = []
    for nd in root.findall("node"):
        lat = float(nd.attrib.get("lat", "0"))
        lon = float(nd.attrib.get("lon", "0"))
        latlons.append((lat, lon))

    lat0 = sum(lat for lat, _ in latlons) / len(latlons)
    lon0 = sum(lon for _, lon in latlons) / len(latlons)

    #Convert every node to local XY meters
    R = 6378137.0
    deg2rad = math.pi / 180.0
    cos0 = math.cos(lat0 * deg2rad)

    tree = ET.parse(osm_path)
    root = tree.getroot()

    # nodes: id -> (x,y) using (lon,lat)
    nodes = {}
    for nd in root.findall("node"):
        nid = int(nd.attrib["id"])
        lat = float(nd.attrib.get("lat", "0"))
        lon = float(nd.attrib.get("lon", "0"))
        x = (lon - lon0) * deg2rad * R * cos0
        y = (lat - lat0) * deg2rad * R
        nodes[nid] = (x, y)

    # Each <way> is an ordered list of node references.
    # This builds ways[way_id] = np.ndarray shape (M,2) polyline in meters.
    # Also keep tags per way for traffic-light extraction.
    ways = {}
    way_tags_by_id = {}
    for wy in root.findall("way"):
        wid = int(wy.attrib["id"])
        refs = [int(n.attrib["ref"]) for n in wy.findall("nd")]
        pts = np.array([nodes[r] for r in refs if r in nodes], dtype=np.float64)
        ways[wid] = pts
        way_tags_by_id[wid] = {t.attrib.get("k"): t.attrib.get("v") for t in wy.findall("tag")}

    lane_centerlines = []

    # Extract traffic light regulatory elements if present.
    # Lanelet2 commonly encodes these as relations with tags:
    #   type=regulatory_element, subtype=traffic_light
    tl_polylines_by_id: Dict[int, np.ndarray] = {}
    for rel in root.findall("relation"):
        tags = {t.attrib.get("k"): t.attrib.get("v") for t in rel.findall("tag")}
        if tags.get("type") != "regulatory_element" or tags.get("subtype") != "traffic_light":
            continue
        try:
            tl_id = int(rel.attrib.get("id")) #traffic light id 
        except Exception:
            continue

        poly = None
        member_way_ids = []
        member_node_ids = []
        for m in rel.findall("member"):
            mtype = m.attrib.get("type")
            ref = m.attrib.get("ref")
            if ref is None:
                continue
            try:
                ref_i = int(ref)
            except Exception:
                continue
            if mtype == "way":
                member_way_ids.append(ref_i)
            elif mtype == "node":
                member_node_ids.append(ref_i)

        for wid in member_way_ids:
            pts = ways.get(wid)
            if pts is None or len(pts) < 2:
                continue
            poly = resample_polyline(pts, 20)
            break

        if poly is None and len(member_node_ids) > 0:
            pts = np.array([nodes[nid] for nid in member_node_ids if nid in nodes], dtype=np.float64)
            if len(pts) >= 2:
                poly = resample_polyline(pts, 20)

        if poly is not None:
            tl_polylines_by_id[tl_id] = poly

    # Also extract traffic light geometry from ways tagged as type=traffic_light.
    # Many SiND maps have ways named like "Traffic light 4" which correspond to the CSV columns.
    for wid, tags in way_tags_by_id.items():
        if (tags.get("type") or "").lower() != "traffic_light":
            continue
        pts = ways.get(wid)
        if pts is None or len(pts) < 2:
            continue
        poly = resample_polyline(pts, 20)
        # Prefer a stable numeric ID from the name tag ("Traffic light N").
        tl_id = None
        name = tags.get("name")
        if isinstance(name, str):
            s = name.strip().lower()
            if s.startswith("traffic light"):
                # Extract last integer in the string.
                parts = [p for p in s.replace("_", " ").split(" ") if p]
                for p in reversed(parts):
                    try:
                        tl_id = int(p)
                        break
                    except Exception:
                        continue
        if tl_id is None:
            tl_id = int(wid)
        tl_polylines_by_id[int(tl_id)] = poly

    # Prefer small numeric IDs (e.g., "Traffic light 1..N") if present.
    # Lanelet2 regulatory-element relation IDs can be huge and won't match SiND CSV columns.
    small_ids = [k for k in tl_polylines_by_id.keys() if 1 <= int(k) <= 64]
    if len(small_ids) > 0:
        tl_polylines_by_id = {int(k): tl_polylines_by_id[int(k)] for k in sorted(set(small_ids))}
    else:
        # Some SiND maps (e.g., Chongqing) use negative/large OSM IDs for TL ways/relations,
        # while the TL-state CSV uses small indices ("Traffic light 1..N").
        # If we didn't find any small numeric IDs, assign stable 1..K IDs in a deterministic order.
        if len(tl_polylines_by_id) > 0:
            ordered = sorted((int(k), v) for k, v in tl_polylines_by_id.items())
            tl_polylines_by_id = {i + 1: poly for i, (_, poly) in enumerate(ordered)}

    # Extract lanelets and form centerlines
    '''
    If both boundary exists resample left and right by 20 points and average the pointwise
    If not, take resampled as a proxy centerline
    '''
    for rel in root.findall("relation"):
        tags = {t.attrib.get("k"): t.attrib.get("v") for t in rel.findall("tag")}
        if tags.get("type") != "lanelet":
            continue
        left_id = None
        right_id = None
        for m in rel.findall("member"):
            if m.attrib.get("type") != "way":
                continue
            role = m.attrib.get("role")
            rid = int(m.attrib.get("ref"))
            if role == "left":
                left_id = rid
            elif role == "right":
                right_id = rid

        left = ways.get(left_id) if left_id is not None else None
        right = ways.get(right_id) if right_id is not None else None

        if left is None and right is None:
            continue

        if left is not None and right is not None:
            l = resample_polyline(left, 20)
            r = resample_polyline(right, 20)
            c = 0.5 * (l + r)
        else:
            c = resample_polyline(left if left is not None else right, 20)

        lane_centerlines.append(c)

    # Fallback: if no lanelets, treat all ways as lanes
    if len(lane_centerlines) == 0:
        for pts in ways.values():
            if len(pts) >= 2:
                lane_centerlines.append(resample_polyline(pts, 20))


    '''
    Cap count and build output arrays
    '''
    lane_centerlines = lane_centerlines[:max_lanes]
    if len(lane_centerlines) == 0:
        road_points = np.zeros((0, 20, 2), dtype=np.float64)
        lane_types = np.zeros((0, 3), dtype=np.float64)
    else:
        road_points = np.stack(lane_centerlines, axis=0).astype(np.float64)
        lane_types = np.stack([onehot3("lane") for _ in range(len(lane_centerlines))], axis=0).astype(np.float64)

    return road_points, lane_types, tl_polylines_by_id

# Creates road_connection_types of shape (L*L, 6) for every ordered pair (i -> j)
def build_lane_lane_types(road_points: np.ndarray, succ_thresh: float = 2.5) -> np.ndarray:
    """
    road_points: (L,20,2)
    Output: (L*L, 6) one-hot type per ordered pair (i->j)
    We'll do: self, succ (end_i near start_j), pred (start_i near end_j), else none.
    left/right initially set to none (can be added later).
    """
    L = road_points.shape[0]
    starts = road_points[:, 0, :]
    ends = road_points[:, -1, :]

    types = np.zeros((L * L, 6), dtype=np.float64)
    idx = 0
    for i in range(L):
        for j in range(L):
            if i == j:
                types[idx] = onehot6_waymo("self")
            else:
                d_succ = np.linalg.norm(ends[i] - starts[j])
                d_pred = np.linalg.norm(starts[i] - ends[j])
                if d_pred < succ_thresh:
                    types[idx] = onehot6_waymo("pred")
                elif d_succ < succ_thresh:
                    types[idx] = onehot6_waymo("succ")
                else:
                    types[idx] = onehot6_waymo("none")
            idx += 1
    return types
# Find and parse a per-record traffic-light state CSV
#looks for a TL/signal CSV file by glob patterns
def _maybe_find_tl_state_csv(rec_dir: Path) -> Optional[Path]:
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

# reads CSV and drops Unnamed:* columns
def _load_tl_states(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    for c in list(df.columns):
        if str(c).startswith("Unnamed"):
            df = df.drop(columns=[c])
    return df


def _extract_sind_tl_wide_schema(df: pd.DataFrame) -> Tuple[Optional[str], Optional[str], List[Tuple[int, str]]]:
    """Extract schema for SiND wide TrafficLight CSVs.

    Expected columns:
      RawFrameID, timestamp(ms), Traffic light 1, Traffic light 2, ...

    Returns (frame_col, timestamp_col, tl_cols) where tl_cols is list of (tl_id, col_name).
    """
    cols_lc = {str(c).strip().lower(): str(c) for c in df.columns}
    frame_col = cols_lc.get("rawframeid") or cols_lc.get("frame_id") or cols_lc.get("frame") or cols_lc.get("frameid")
    ts_col = cols_lc.get("timestamp(ms)") or cols_lc.get("timestamp_ms") or cols_lc.get("timestamp")

    vehicle_cols: List[Tuple[int, str]] = []
    pedestrian_cols: List[Tuple[int, str]] = []
    other_cols: List[Tuple[int, str]] = []

    for c in df.columns:
        cs = str(c).strip()
        cl = cs.lower()
        if "traffic light" not in cl:
            continue
        parts = [p for p in cl.replace("_", " ").split(" ") if p]
        tl_id = None
        for p in reversed(parts):
            try:
                tl_id = int(p)
                break
            except Exception:
                continue
        if tl_id is None:
            continue

        pair = (int(tl_id), cs)
        if "vehicle" in cl:
            vehicle_cols.append(pair)
        elif "pedestrian" in cl:
            pedestrian_cols.append(pair)
        else:
            other_cols.append(pair)

    tl_cols = vehicle_cols if len(vehicle_cols) > 0 else (other_cols if len(other_cols) > 0 else pedestrian_cols)
    tl_cols.sort(key=lambda x: x[0])
    return frame_col, ts_col, tl_cols

# maps various formats to "green_light" / "red_light" (yellow treated as red)
def _tl_state_to_lane_type(val) -> Optional[str]:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    if isinstance(val, str):
        s = val.strip().lower()
        if "green" in s or s == "g":
            return "green_light"
        if "red" in s or s == "r":
            return "red_light"
        if "yellow" in s or "amber" in s or s == "y":
            return "red_light"
        return None
    try:
        n = int(val)
    except Exception:
        return None
    # SiND TrafficLight CSVs often use numeric codes per signal head.
    # Empirically we observe {0,1,3} where 3 corresponds to "green" and 1 to "red".
    # Yellow/unknown are treated as red for training simplicity.
    if n == 3:
        return "green_light"
    if n in (0, 1, 2):
        return "red_light"
    return None

# creates a dict mapping (frame_id, tl_id) -> lane_type
def _get_tl_frame_mapping(df: pd.DataFrame) -> Dict[Tuple[int, int], str]:
    cols = {str(c).strip().lower(): c for c in df.columns}

    # Support the SiND wide format:
    #   RawFrameID,timestamp(ms),Traffic light 1,...,Traffic light 8
    frame_col = cols.get("rawframeid") or cols.get("frame_id") or cols.get("frame") or cols.get("frameid")
    if frame_col is None:
        return {}

    # Find traffic light columns like "Traffic light 1" or "Vehicle Traffic light 1".
    vehicle_cols: List[Tuple[int, str]] = []
    pedestrian_cols: List[Tuple[int, str]] = []
    other_cols: List[Tuple[int, str]] = []
    for c in df.columns:
        cs = str(c).strip()
        cl = cs.lower()
        if "traffic light" not in cl:
            continue
        # Extract trailing integer ID.
        parts = [p for p in cl.replace("_", " ").split(" ") if p]
        tl_id = None
        for p in reversed(parts):
            try:
                tl_id = int(p)
                break
            except Exception:
                continue
        if tl_id is None:
            continue
        pair = (int(tl_id), cs)
        if "vehicle" in cl:
            vehicle_cols.append(pair)
        elif "pedestrian" in cl:
            pedestrian_cols.append(pair)
        else:
            other_cols.append(pair)

    tl_cols = vehicle_cols if len(vehicle_cols) > 0 else (other_cols if len(other_cols) > 0 else pedestrian_cols)

    # Fall back to the old long format if no wide TL columns exist.
    if len(tl_cols) == 0:
        id_col = cols.get("tl_id") or cols.get("traffic_light_id") or cols.get("id")
        state_col = cols.get("state") or cols.get("status") or cols.get("color")
        if id_col is None or state_col is None:
            return {}
        mapping: Dict[Tuple[int, int], str] = {}
        for _, r in df.iterrows():
            try:
                frame_id = int(r[frame_col])
                tl_id = int(r[id_col])
            except Exception:
                continue
            lane_type = _tl_state_to_lane_type(r[state_col])
            if lane_type is None:
                continue
            mapping[(frame_id, tl_id)] = lane_type
        return mapping

    mapping: Dict[Tuple[int, int], str] = {}
    for _, r in df.iterrows():
        try:
            frame_id = int(r[frame_col])
        except Exception:
            continue
        for tl_id, col in tl_cols:
            lane_type = _tl_state_to_lane_type(r[col])
            if lane_type is None:
                continue
            mapping[(frame_id, int(tl_id))] = lane_type
    return mapping

# Returns a complete bipartite edge list of shape (2, n_src*n_dst)
# as a torch tensor, where every source connects to every destination.
def full_edge_index(n_src: int, n_dst: int) -> torch.Tensor:
    src = np.repeat(np.arange(n_src, dtype=np.int64), n_dst)
    dst = np.tile(np.arange(n_dst, dtype=np.int64), n_src)
    return torch.from_numpy(np.stack([src, dst], axis=0))


def crop_lanes_by_radius(
    road_points: np.ndarray,
    lane_types: Optional[np.ndarray],
    radius_m: Optional[float],
    max_lanes: Optional[int] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Keep only lanes close to origin (after centering).

    We compute each polyline's minimum distance to the origin and keep those within
    radius_m. If max_lanes is set, we keep the closest max_lanes.
    """
    if radius_m is None:
        return road_points, lane_types
    if road_points is None or road_points.size == 0:
        return road_points, lane_types

    radius_m = float(radius_m)
    if radius_m <= 0:
        return np.zeros((0, 20, 2), dtype=np.float64), (np.zeros((0, 3), dtype=np.float64) if lane_types is not None else None)

    d = np.linalg.norm(road_points, axis=-1)  # (L,20)
    dmin = d.min(axis=1)  # (L,)
    keep = np.where(dmin <= radius_m)[0]
    if keep.size == 0:
        return np.zeros((0, 20, 2), dtype=np.float64), (np.zeros((0, 3), dtype=np.float64) if lane_types is not None else None)

    # Sort by proximity to origin.
    order = keep[np.argsort(dmin[keep])]
    if max_lanes is not None:
        order = order[: int(max_lanes)]

    rp = road_points[order]
    lt = lane_types[order] if lane_types is not None else None
    return rp.astype(np.float64), (lt.astype(np.float64) if lt is not None else None)

# reads vehicle/pedestrian CSVs and cleans unnamed columns.
def read_tracks(csv_path: Path, has_leading_index_col: bool = False) -> pd.DataFrame:
    if has_leading_index_col:
        df = pd.read_csv(csv_path, index_col=0)
    else:
        df = pd.read_csv(csv_path)
    # drop accidental unnamed columns
    for c in list(df.columns):
        if str(c).startswith("Unnamed"):
            df = df.drop(columns=[c])
    return df

# Estimate a coarse rotation (0/90/180/270) that best aligns agents to lane centerlines.
def _estimate_agent_transform(
    agent_xy: np.ndarray,
    road_points: np.ndarray,
    candidate_degs=(0, 90, 180, 270),
    candidate_flips=((False, False), (True, False), (False, True), (True, True)),
    max_agents: int = 2000,
    max_lane_points: int = 6000,
    min_improve_m: float = 0.5,
    search_radius_m: float = 50.0,  # Range to search for shift (covers your 30m offset)
    step_size_m: float = 2.0        # Step size (accuracy)
) -> Tuple[float, bool, bool, float, float]:
    
    # 1. Validation & Sampling (Standard)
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

    # 2. Distance Function
    def _median_min_dist(xy_t: np.ndarray) -> float:
        chunk = 512
        mins = []
        for i in range(0, xy_t.shape[0], chunk):
            a = xy_t[i:i + chunk]
            diff = a[:, None, :] - rp[None, :, :]
            d2 = np.sum(diff * diff, axis=-1)
            mins.append(np.sqrt(np.min(d2, axis=1)))
        return float(np.median(np.concatenate(mins, axis=0)))

    # 3. Grid Search for Rotation, Flip, AND Translation
    best = (float("inf"), 0.0, False, False, 0.0, 0.0) # score, deg, flip_x, flip_y, dx, dy
    
    # Create search grid for offsets
    grid_vals = np.arange(-search_radius_m, search_radius_m + 0.1, step_size_m)
    
    print(f"[INFO] Auto-aligning... Scanning {len(candidate_degs)} rotations * 4 flips * {len(grid_vals)**2} offsets...")

    for deg in candidate_degs:
        rad = math.radians(float(deg))
        c, s = math.cos(rad), math.sin(rad)
        rot = np.array([[c, -s], [s, c]], dtype=np.float64)
        
        for flip_x, flip_y in candidate_flips:
            # Prepare rotated/flipped base
            base_xy = xy.copy()
            if flip_x: base_xy[:, 0] *= -1.0
            if flip_y: base_xy[:, 1] *= -1.0
            if deg != 0: base_xy = base_xy @ rot.T
            
            # Search Translation (X and Y shifts)
            for dx in grid_vals:
                for dy in grid_vals:
                    score = _median_min_dist(base_xy + np.array([dx, dy]))
                    if score < best[0]:
                        best = (score, float(deg), bool(flip_x), bool(flip_y), float(dx), float(dy))

    print(f"[INFO] Found Best: Rot={best[1]}, FlipX={best[2]}, FlipY={best[3]}, Offset=({best[4]:.1f}, {best[5]:.1f})")
    return best[1], best[2], best[3], best[4], best[5]


# Pulls rows for that frame from vehicles and pedestrians.
# Builds agent_states rows [x,y,speed,cos(yaw),sin(yaw),length,width]
def build_agents_at_frame(veh_df: pd.DataFrame, ped_df: pd.DataFrame, frame_id: int,
                          max_agents: int = 64, max_dist: float = 120.0):
    # Vehicles at frame
    v = veh_df[veh_df["frame_id"] == frame_id]
    p = ped_df[ped_df["frame_id"] == frame_id]

    agents = []
    types = []

    # Vehicle mapping to one-hot (vehicle, pedestrian, cyclist)
    def veh_onehot(agent_type_val):
        # be tolerant to str/int
        s = str(agent_type_val).lower()
        if "bicy" in s or "motor" in s or "cycle" in s:
            return np.array([0, 0, 1], dtype=np.float64)
        return np.array([1, 0, 0], dtype=np.float64)

    # Vehicles: use provided yaw_rad, length, width
    for _, r in v.iterrows():
        x, y = float(r["x"]), float(r["y"])
        vx, vy = float(r.get("vx", 0.0)), float(r.get("vy", 0.0))
        # SiND vehicle tracks often contain both yaw_rad and heading_rad.
        # heading_rad tends to align better with lane direction and the velocity vector.
        yaw_val = r.get("heading_rad", None)
        if yaw_val is None:
            yaw_val = r.get("yaw_rad", 0.0)
        try:
            yaw = float(yaw_val)
        except Exception:
            yaw = 0.0

        # If velocity is available and non-trivial, prefer its direction.
        if (abs(vx) + abs(vy)) > 1e-3:
            yaw = math.atan2(vy, vx)
        length = float(r.get("length", 4.5))
        width = float(r.get("width", 1.8))
        speed = math.hypot(vx, vy)
        cos_yaw = math.cos(yaw)
        sin_yaw = math.sin(yaw)
        agents.append([x, y, speed, cos_yaw, sin_yaw, length, width])
        types.append(veh_onehot(r.get("agent_type", "vehicle")))

    # Pedestrians: derive yaw from velocity, default size
    # Pedestrians: derive yaw from velocity, default size
    for _, r in p.iterrows():
        x, y = float(r["x"]), float(r["y"])
        vx, vy = float(r.get("vx", 0.0)), float(r.get("vy", 0.0))
        yaw = math.atan2(vy, vx) if (abs(vx) + abs(vy)) > 1e-6 else 0.0

        speed = math.hypot(vx, vy)
        cos_yaw = math.cos(yaw)
        sin_yaw = math.sin(yaw)

        length, width = 0.7, 0.7
        agents.append([x, y, speed, cos_yaw, sin_yaw, length, width])
        types.append(np.array([0, 1, 0], dtype=np.float64))

    if len(agents) == 0:
        return np.zeros((0, 7), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)

    A = np.array(agents, dtype=np.float64)
    T = np.stack(types, axis=0).astype(np.float64)

    # Keep closest to mean position (rough center) to limit agent count
    center = A[:, :2].mean(axis=0)
    dist = np.linalg.norm(A[:, :2] - center[None, :], axis=1)
    keep = np.argsort(dist)

    # distance gate then max_agents
    keep = [i for i in keep if dist[i] <= max_dist][:max_agents]
    A = A[keep]
    T = T[keep]

    # Put a pseudo-ego as first row: closest "vehicle" to center, else closest overall
    veh_mask = T[:, 0] > 0.5
    if veh_mask.any():
        cand = np.where(veh_mask)[0]
        ego = cand[np.argmin(np.linalg.norm(A[cand, :2] - center[None, :], axis=1))]
    else:
        ego = int(np.argmin(np.linalg.norm(A[:, :2] - center[None, :], axis=1)))

    if ego != 0:
        A[[0, ego]] = A[[ego, 0]]
        T[[0, ego]] = T[[ego, 0]]

    return A, T


def main():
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
            "Include traffic-light polylines (best-effort). If a per-record TL state CSV is not found, "
            "all traffic lights are labeled as red_light by default."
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
    args = ap.parse_args()

    raw_latest = Path(args.raw_latest)
    splits_dir = Path(args.splits_dir)
    out_root = Path(args.out_root)

    # cache maps per city
    map_cache = {}

    def city_map_path(city: str) -> Path:
        # pick first .osm in city dir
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
        "records_with_tl_csv": 0,
        "records_with_any_appended": 0,
        "frames": 0,
        "frames_with_any_appended": 0,
        "appended_polylines": 0,
        "missing_state_entries": 0,
        "label_green": 0,
        "label_red": 0,
    }
    for split in splits:
        split_file = splits_dir / f"{split}.txt"
        if not split_file.exists():
            # Allow running with train-only by omitting val/test files.
            continue
        split_list = split_file.read_text().strip().splitlines()
        out_dir = out_root / split
        out_dir.mkdir(parents=True, exist_ok=True)

        for item in split_list:
            item = str(item).strip()
            if not item or item.startswith("#"):
                continue

            # Split files can contain either:
            #   - "City/Recording" lines (most specific)
            #   - "City" lines (process all recordings under the city)
            if "/" in item:
                rec_items = [item]
            else:
                city_dir = raw_latest / item
                if not city_dir.exists():
                    print(f"[WARN] Skipping unknown city split entry: {item!r}")
                    continue
                rec_items = []
                for p in sorted(city_dir.iterdir()):
                    if p.is_dir():
                        rec_items.append(f"{item}/{p.name}")
                if len(rec_items) == 0:
                    print(f"[WARN] No recordings found under city: {item!r}")
                    continue

            for rec_item in rec_items:
                city, rec = rec_item.split("/", 1)
                rec_dir = raw_latest / city / rec

                veh_path = rec_dir / "Veh_smoothed_tracks.csv"
                ped_path = rec_dir / "Ped_smoothed_tracks.csv"

                if not veh_path.exists() or not ped_path.exists():
                    # skip incomplete records
                    continue

                veh_df = read_tracks(veh_path, has_leading_index_col=True)  # has leading empty column
                ped_df = read_tracks(ped_path, has_leading_index_col=False)

                # load/cache road points
                if city not in map_cache:
                    osm_path = city_map_path(city)
                    road_points_raw, lane_types_base, tl_polys_by_id = parse_lanelet_osm(osm_path, max_lanes=args.max_lanes)
                    map_mean_center = road_points_raw.reshape(-1, 2).mean(axis=0) if road_points_raw.size > 0 else np.zeros(2)
                    map_cache[city] = (road_points_raw, lane_types_base, tl_polys_by_id, map_mean_center)
                road_points_raw, lane_types_base, tl_polys_by_id, map_mean_center = map_cache[city]

            # Choose a stable center for this recording.
            if args.center_mode == "none":
                center_xy = np.zeros(2, dtype=np.float64)
            elif args.center_mode == "map_mean":
                center_xy = np.asarray(map_mean_center, dtype=np.float64)
            else:
                # Use recording's overall agent position as reference to pick the right intersection.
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

            # Apply centering to base map for this recording.
            road_points = road_points_raw - center_xy[None, None, :]
            road_points, lane_types_base = crop_lanes_by_radius(
                road_points,
                lane_types_base,
                radius_m=args.lane_crop_radius_m,
                max_lanes=args.max_lanes,
            )

            # Optional: rotate agents (not lanes) to align with map frame.
            # --- START REPLACEMENT BLOCK ---
            
            # 1. Initialize variables (Safe defaults)
            agent_rotation_deg = 0.0
            agent_flip_x = False
            agent_flip_y = False
            best_dx = 0.0  # Initialize translation to 0
            best_dy = 0.0

            auto_transform = (args.agent_rotation == "auto") or (args.agent_flip == "auto")
            
            if auto_transform:
                agent_xy = []
                if len(veh_df) > 0:
                    agent_xy.append(veh_df[["x", "y"]].to_numpy(dtype=np.float64, copy=True))
                if len(ped_df) > 0:
                    agent_xy.append(ped_df[["x", "y"]].to_numpy(dtype=np.float64, copy=True))
                
                if len(agent_xy) > 0:
                    agent_xy = np.concatenate(agent_xy, axis=0)
                    # Center agents relative to the map center before calculating transform
                    agent_xy = agent_xy - center_xy[None, :]
                    
                    # Call the NEW function that returns 5 values
                    agent_rotation_deg, agent_flip_x, agent_flip_y, best_dx, best_dy = _estimate_agent_transform(agent_xy, road_points)              
                    print(f"[INFO] Auto-align: Rot={agent_rotation_deg}, Flip={agent_flip_x}/{agent_flip_y}, Offset=({best_dx:.2f}, {best_dy:.2f})")
            else:
                # Manual Mode
                agent_rotation_deg = float(args.agent_rotation)
                if args.agent_flip in ("x", "xy"):
                    agent_flip_x = True
                if args.agent_flip in ("y", "xy"):
                    agent_flip_y = True
                # best_dx and best_dy remain 0.0 here

            agent_rotation_rad = math.radians(agent_rotation_deg)
            # --- END REPLACEMENT BLOCK ---
            tl_state_map: Dict[Tuple[int, int], str] = {}
            tl_df: Optional[pd.DataFrame] = None
            tl_wide_frame_col: Optional[str] = None
            tl_wide_ts_col: Optional[str] = None
            tl_wide_cols: List[Tuple[int, str]] = []
            tl_ts_values: Optional[np.ndarray] = None
            if args.include_traffic_lights:
                tl_csv = _maybe_find_tl_state_csv(rec_dir)
                if tl_csv is not None:
                    tl_df = _load_tl_states(tl_csv)
                    tl_state_map = _get_tl_frame_mapping(tl_df)
                    tl_wide_frame_col, tl_wide_ts_col, tl_wide_cols = _extract_sind_tl_wide_schema(tl_df)
                    if tl_wide_ts_col is not None:
                        try:
                            tl_ts_values = pd.to_numeric(tl_df[tl_wide_ts_col], errors="coerce").to_numpy(dtype=np.float64)
                        except Exception:
                            tl_ts_values = None

            tl_dbg = None
            if args.debug_tl and args.include_traffic_lights:
                tl_global["records"] += 1
                has_osm = len(tl_polys_by_id) > 0
                has_csv = len(tl_state_map) > 0
                if has_osm:
                    tl_global["records_with_tl_osm"] += 1
                if has_csv:
                    tl_global["records_with_tl_csv"] += 1

                tl_ids_osm = set(int(k) for k in tl_polys_by_id.keys())
                tl_ids_csv = set(int(tl_id) for (_, tl_id) in tl_state_map.keys())
                matched = tl_ids_osm.intersection(tl_ids_csv)

                print("\n[TL-DEBUG] record=", f"{city}/{rec}")
                print("[TL-DEBUG] tl_osm=", len(tl_ids_osm), "tl_csv_ids=", len(tl_ids_csv), "matched=", len(matched))
                if args.include_traffic_lights:
                    print("[TL-DEBUG] tl_csv_path=", str(_maybe_find_tl_state_csv(rec_dir)))

                tl_dbg = {
                    "printed_frames": 0,
                    "frames_total": 0,
                    "frames_with_any": 0,
                    "appended": 0,
                    "missing": 0,
                    "green": 0,
                    "red": 0,
                }

            # choose frames to sample
            frames = np.union1d(veh_df["frame_id"].unique(), ped_df["frame_id"].unique())
            frames = np.sort(frames.astype(int))
            frames = frames[::max(1, args.stride)]
            frames = frames[:args.max_scenes_per_record]

            # Build a mapping from frame_id -> timestamp_ms for timestamp-based TL matching.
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

            # Prefer timestamp-based matching for SiND TL CSVs (robust to sparse RawFrameID rows).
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
                    veh_df, ped_df, int(frame_id),
                    max_agents=args.max_agents
                )
                
                # shift agents by same map center
                # shift agents by same map center
                if agent_states.shape[0] > 0:
                    agent_states[:, 0] -= center_xy[0]
                    agent_states[:, 1] -= center_xy[1]
                    
                    # Apply Flip & Rotation
                    if agent_flip_x or agent_flip_y or agent_rotation_rad != 0.0:
                        c = math.cos(agent_rotation_rad)
                        s = math.sin(agent_rotation_rad)
                        rot = np.array([[c, -s], [s, c]], dtype=np.float64)
                        if agent_flip_x:
                            agent_states[:, 0] *= -1.0
                            agent_states[:, 3] *= -1.0
                        if agent_flip_y:
                            agent_states[:, 1] *= -1.0
                            agent_states[:, 4] *= -1.0
                        if agent_rotation_rad != 0.0:
                            agent_states[:, :2] = agent_states[:, :2] @ rot.T
                            headings = agent_states[:, 3:5] @ rot.T
                            agent_states[:, 3] = headings[:, 0]
                            agent_states[:, 4] = headings[:, 1]

                    # --- ADD THIS: Apply the Auto-Translation ---
                    agent_states[:, 0] += best_dx
                    agent_states[:, 1] += best_dy

                road_points_frame = road_points
                lane_types_frame = lane_types_base

                if args.include_traffic_lights and len(tl_polys_by_id) > 0:
                    tl_polys = []
                    tl_types = []
                    missing_state = 0
                    n_green = 0
                    n_red = 0

                    # If we can, pick the closest TL CSV row by timestamp once per frame.
                    tl_row = None
                    if use_tl_timestamp_matching:
                        ts = frame_ts_map.get(int(frame_id))
                        if ts is not None:
                            # argmin(|tl_ts - ts|)
                            j = int(np.nanargmin(np.abs(tl_ts_values - float(ts))))
                            try:
                                tl_row = tl_df.iloc[j]
                            except Exception:
                                tl_row = None

                    for tl_id, poly in tl_polys_by_id.items():
                        lbl0 = None
                        if tl_row is not None:
                            # Wide schema: use "Traffic light N" columns.
                            col = None
                            for tid, cname in tl_wide_cols:
                                if int(tid) == int(tl_id):
                                    col = cname
                                    break
                            if col is not None:
                                lbl0 = _tl_state_to_lane_type(tl_row[col])
                        if lbl0 is None and len(tl_state_map) > 0:
                            # Fallback: direct frame-id mapping if available.
                            key = (int(frame_id), int(tl_id))
                            lbl0 = tl_state_map.get(key)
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
                    if len(tl_polys) > 0:
                        tl_polys_np = np.stack(tl_polys, axis=0).astype(np.float64)
                        tl_types_np = np.stack(tl_types, axis=0).astype(np.float64)
                        tl_polys_np = tl_polys_np - center_xy[None, None, :]

                        # Optional crop for TL polylines as well.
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

                        if tl_dbg is not None:
                            tl_dbg["frames_total"] += 1
                            tl_dbg["frames_with_any"] += 1
                            tl_dbg["appended"] += int(tl_polys_np.shape[0])
                            tl_dbg["missing"] += missing_state
                            tl_dbg["green"] += n_green
                            tl_dbg["red"] += n_red

                            tl_global["frames"] += 1
                            tl_global["frames_with_any_appended"] += 1
                            tl_global["appended_polylines"] += int(tl_polys_np.shape[0])
                            tl_global["missing_state_entries"] += int(missing_state)
                            tl_global["label_green"] += int(n_green)
                            tl_global["label_red"] += int(n_red)

                            if tl_dbg["printed_frames"] < int(args.debug_tl_max_frames):
                                print(
                                    "[TL-DEBUG] frame=",
                                    int(frame_id),
                                    "appended=",
                                    int(tl_polys_np.shape[0]),
                                    "green=",
                                    int(n_green),
                                    "red=",
                                    int(n_red),
                                    "missing_states=",
                                    int(missing_state),
                                )
                                tl_dbg["printed_frames"] += 1

                L = road_points_frame.shape[0]
                N = agent_states.shape[0]

                sample = {
                    "idx": int(global_idx),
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
                with out_path.open("wb") as f:
                    pickle.dump(sample, f, protocol=pickle.HIGHEST_PROTOCOL)

                global_idx += 1

            if tl_dbg is not None:
                if tl_dbg["frames_with_any"] > 0:
                    tl_global["records_with_any_appended"] += 1
                print(
                    "[TL-DEBUG] record_summary frames_with_tl=",
                    int(tl_dbg["frames_with_any"]),
                    "/",
                    int(tl_dbg["frames_total"]),
                    "appended_total=",
                    int(tl_dbg["appended"]),
                    "green_total=",
                    int(tl_dbg["green"]),
                    "red_total=",
                    int(tl_dbg["red"]),
                    "missing_total=",
                    int(tl_dbg["missing"]),
                )

    if args.debug_tl and args.include_traffic_lights:
        print("\n[TL-DEBUG] GLOBAL SUMMARY")
        for k in [
            "records",
            "records_with_tl_osm",
            "records_with_tl_csv",
            "records_with_any_appended",
            "frames_with_any_appended",
            "appended_polylines",
            "label_green",
            "label_red",
            "missing_state_entries",
        ]:
            print(f"[TL-DEBUG] {k}=", tl_global[k])


"""Legacy entrypoint for SiND preprocessing (kept for backward compatibility).

The implementation has been refactored into:
  - data_processing.sind.geometry
  - data_processing.sind.io_utils
  - data_processing.sind.features
  - data_processing.sind.traffic_light
  - data_processing.sind.preprocess

This module intentionally re-exports the refactored symbols so any existing
imports keep working.
"""


# Re-export refactored implementations (override any legacy definitions above).
from . import features as _features  # noqa: E402
from . import geometry as _geometry  # noqa: E402
from . import io_utils as _io_utils  # noqa: E402
from . import traffic_light as _traffic_light  # noqa: E402

LANE_CONN_WAYMO = _features.LANE_CONN_WAYMO
LANE_TYPE = _features.LANE_TYPE
onehot6_waymo = _features.onehot6_waymo
onehot3 = _features.onehot3
full_edge_index = _features.full_edge_index
build_lane_lane_types = _features.build_lane_lane_types
build_agents_at_frame = _features.build_agents_at_frame

estimate_intersection_center = _geometry.estimate_intersection_center
resample_polyline = _geometry.resample_polyline
crop_lanes_by_radius = _geometry.crop_lanes_by_radius
_estimate_agent_transform = _geometry.estimate_agent_transform
apply_agent_transform_inplace = _geometry.apply_agent_transform_inplace

parse_lanelet_osm = _io_utils.parse_lanelet_osm
read_tracks = _io_utils.read_tracks

_maybe_find_tl_state_csv = _traffic_light.maybe_find_tl_state_csv
_load_tl_states = _traffic_light.load_tl_states
_extract_sind_tl_wide_schema = _traffic_light.extract_sind_tl_wide_schema
_tl_state_to_lane_type = _traffic_light.tl_state_to_lane_type
_get_tl_frame_mapping = _traffic_light.get_tl_frame_mapping


def main(argv=None):
    from .preprocess import main as _main

    return _main(argv)


if __name__ == "__main__":
    main()
