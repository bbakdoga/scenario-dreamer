from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from .features import onehot_lane_type
from .geometry import resample_polyline
from .traffic_light import extract_tl_polylines_by_id


def parse_lanelet_osm(osm_path: Path, max_lanes: int = 256):
    """Load a Lanelet2 .osm map and return lane centerlines and traffic-light polylines.

    Returns:
        road_points: (L, 20, 2)
        lane_types: (L, 4)
        tl_polylines_by_id: dict[int, (20, 2)]
    """
    tree = ET.parse(osm_path)
    root = tree.getroot()

    latlons = []
    for nd in root.findall("node"):
        lat = float(nd.attrib.get("lat", "0"))
        lon = float(nd.attrib.get("lon", "0"))
        latlons.append((lat, lon))

    lat0 = sum(lat for lat, _ in latlons) / max(1, len(latlons))
    lon0 = sum(lon for _, lon in latlons) / max(1, len(latlons))

    R = 6378137.0
    deg2rad = math.pi / 180.0
    cos0 = math.cos(lat0 * deg2rad)

    nodes: Dict[int, Tuple[float, float]] = {}
    for nd in root.findall("node"):
        nid = int(nd.attrib["id"])
        lat = float(nd.attrib.get("lat", "0"))
        lon = float(nd.attrib.get("lon", "0"))
        x = (lon - lon0) * deg2rad * R * cos0
        y = (lat - lat0) * deg2rad * R
        nodes[nid] = (x, y)

    ways: Dict[int, np.ndarray] = {}
    way_tags_by_id: Dict[int, Dict[str, str]] = {}
    for wy in root.findall("way"):
        wid = int(wy.attrib["id"])
        refs = [int(n.attrib["ref"]) for n in wy.findall("nd")]
        pts = np.array([nodes[r] for r in refs if r in nodes], dtype=np.float64)
        ways[wid] = pts
        way_tags_by_id[wid] = {t.attrib.get("k"): t.attrib.get("v") for t in wy.findall("tag")}

    tl_polylines_by_id = extract_tl_polylines_by_id(root=root, ways=ways, way_tags_by_id=way_tags_by_id, nodes=nodes)

    lane_centerlines = []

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

    if len(lane_centerlines) == 0:
        for pts in ways.values():
            if len(pts) >= 2:
                lane_centerlines.append(resample_polyline(pts, 20))

    lane_centerlines = lane_centerlines[: int(max_lanes)]
    if len(lane_centerlines) == 0:
        road_points = np.zeros((0, 20, 2), dtype=np.float64)
        lane_types = np.zeros((0, len(onehot_lane_type("lane"))), dtype=np.float64)
    else:
        road_points = np.stack(lane_centerlines, axis=0).astype(np.float64)
        lane_types = np.stack([onehot_lane_type("lane") for _ in range(len(lane_centerlines))], axis=0).astype(np.float64)

    return road_points, lane_types, tl_polylines_by_id


def read_tracks(csv_path: Path, has_leading_index_col: bool = False) -> pd.DataFrame:
    """Read a SiND tracks CSV and drop accidental unnamed columns."""
    if has_leading_index_col:
        df = pd.read_csv(csv_path, index_col=0)
    else:
        df = pd.read_csv(csv_path)

    for c in list(df.columns):
        if str(c).startswith("Unnamed"):
            df = df.drop(columns=[c])

    return df
