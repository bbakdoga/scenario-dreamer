from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np


def _empty_lane_types_like(lane_types: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if lane_types is None:
        return None
    lane_dim = int(lane_types.shape[1]) if lane_types.ndim == 2 else 0
    return np.zeros((0, lane_dim), dtype=np.float64)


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

    starts = road_points[:, 0, :]
    ends = road_points[:, -1, :]
    endpoints = np.concatenate([starts, ends], axis=0).astype(np.float64)
    if endpoints.shape[0] == 0:
        return None

    bin_size_m = float(bin_size_m)
    if bin_size_m <= 0:
        return None

    qx = np.floor(endpoints[:, 0] / bin_size_m).astype(np.int64)
    qy = np.floor(endpoints[:, 1] / bin_size_m).astype(np.int64)
    keys = np.stack([qx, qy], axis=1)

    uniq, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)

    cand_bins = np.where(counts >= int(min_count))[0]
    if cand_bins.size == 0:
        cand_bins = np.array([int(np.argmax(counts))], dtype=np.int64)

    cand_centers = []
    for b in cand_bins:
        pts = endpoints[inv == b]
        if pts.size == 0:
            continue
        cand_centers.append(pts.mean(axis=0))

    if len(cand_centers) == 0:
        return None

    cand_centers = np.stack(cand_centers, axis=0)
    if ref_xy is None:
        b0 = int(cand_bins[np.argmax(counts[cand_bins])])
        return endpoints[inv == b0].mean(axis=0)

    ref_xy = np.asarray(ref_xy, dtype=np.float64).reshape(2)
    d = np.linalg.norm(cand_centers - ref_xy[None, :], axis=1)
    return cand_centers[int(np.argmin(d))]


def resample_polyline(pts: np.ndarray, n: int = 20) -> np.ndarray:
    """Resample a polyline to a fixed number of points via arc-length interpolation.

    Args:
        pts: (M, 2)
        n: output point count

    Returns:
        (n, 2) float64
    """
    if pts is None or len(pts) == 0:
        return np.zeros((n, 2), dtype=np.float64)
    if len(pts) == 1:
        return np.repeat(np.asarray(pts, dtype=np.float64), n, axis=0)

    pts = np.asarray(pts, dtype=np.float64)
    seg = np.linalg.norm(pts[1:] - pts[:-1], axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(s[-1])
    if total < 1e-6:
        return np.repeat(pts[:1], n, axis=0)

    t = np.linspace(0.0, total, int(n))
    out = np.zeros((int(n), 2), dtype=np.float64)
    j = 0
    for i, ti in enumerate(t):
        while j < len(s) - 2 and s[j + 1] < ti:
            j += 1
        s0, s1 = float(s[j]), float(s[j + 1])
        p0, p1 = pts[j], pts[j + 1]
        alpha = 0.0 if (s1 - s0) < 1e-9 else (float(ti) - s0) / (s1 - s0)
        out[i] = (1.0 - alpha) * p0 + alpha * p1
    return out


def crop_lanes_by_radius(
    road_points: np.ndarray,
    lane_types: Optional[np.ndarray],
    radius_m: Optional[float],
    max_lanes: Optional[int] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Keep only lanes close to origin (after centering)."""
    if radius_m is None:
        return road_points, lane_types
    if road_points is None or road_points.size == 0:
        return road_points, lane_types

    radius_m = float(radius_m)
    if radius_m <= 0:
        empty_rp = np.zeros((0, 20, 2), dtype=np.float64)
        empty_lt = _empty_lane_types_like(lane_types)
        return empty_rp, empty_lt

    d = np.linalg.norm(road_points, axis=-1)  # (L, P)
    dmin = d.min(axis=1)
    keep = np.where(dmin <= radius_m)[0]
    if keep.size == 0:
        empty_rp = np.zeros((0, 20, 2), dtype=np.float64)
        empty_lt = _empty_lane_types_like(lane_types)
        return empty_rp, empty_lt

    order = keep[np.argsort(dmin[keep])]
    if max_lanes is not None:
        order = order[: int(max_lanes)]

    rp = road_points[order].astype(np.float64)
    lt = lane_types[order].astype(np.float64) if lane_types is not None else None
    return rp, lt


def estimate_agent_transform(
    agent_xy: np.ndarray,
    road_points: np.ndarray,
    agent_speeds: Optional[np.ndarray] = None,
    candidate_degs=(0,),
    candidate_flips=((False, False),),
    max_lane_points: int = 6000,
    max_agents: int = 2000,
    search_radius_m: float = 50.0,
    step_size_m: float = 3.0,
) -> Tuple[float, bool, bool, float, float]:
    """
    Estimate translation (dx, dy), rotation, and flip to align agents to lanes.
    """
    
    # 1. Validation
    if agent_xy is None or agent_xy.size == 0:
        return 0.0, False, False, 0.0, 0.0
    if road_points is None or np.asarray(road_points).size == 0:
        return 0.0, False, False, 0.0, 0.0

    # 2. Prepare Map Points
    rp = np.asarray(road_points, dtype=np.float64).reshape(-1, 2)
    rp = rp[np.isfinite(rp).all(axis=1)]
    if rp.size > max_lane_points:
        idx = np.linspace(0, rp.shape[0] - 1, int(max_lane_points), dtype=np.int64)
        rp = rp[idx]

    # 3. Prepare Agent Points
    xy = np.asarray(agent_xy, dtype=np.float64).reshape(-1, 2)
    
    if agent_speeds is not None:
        moving_mask = agent_speeds > 1.0
        if np.sum(moving_mask) > 5:
            xy = xy[moving_mask]

    xy = xy[np.isfinite(xy).all(axis=1)]
    if xy.size > max_agents:
        idx = np.linspace(0, xy.shape[0] - 1, int(max_agents), dtype=np.int64)
        xy = xy[idx]

    # 4. Distance Scorer
    def _median_min_dist(xy_t: np.ndarray) -> float:
        chunk = 512
        mins = []
        for i in range(0, xy_t.shape[0], chunk):
            a = xy_t[i : i + chunk]
            diff = a[:, None, :] - rp[None, :, :]
            d2 = np.sum(diff * diff, axis=-1)
            mins.append(np.sqrt(np.min(d2, axis=1)))
        return float(np.median(np.concatenate(mins, axis=0)))

    # 5. Grid Search (Rotation + Flip + Translation)
    best = (float("inf"), 0.0, False, False, 0.0, 0.0)  # score, rot, fx, fy, dx, dy
    
    grid_vals = np.arange(-float(search_radius_m), float(search_radius_m) + 0.1, float(step_size_m))

    print(f"[INFO] Auto-aligning: Checking {len(candidate_degs)} rotations and {len(candidate_flips)} flips...")

    for fx, fy in candidate_flips:
        # Apply Flip
        base_flipped = xy.copy()
        if fx: base_flipped[:, 0] *= -1
        if fy: base_flipped[:, 1] *= -1

        for deg in candidate_degs:
            rad = math.radians(deg)
            # Apply Rotation
            c, s = math.cos(rad), math.sin(rad)
            rot_mat = np.array([[c, -s], [s, c]])
            base_rotated = base_flipped @ rot_mat.T

            # Apply Translation Search
            for dx in grid_vals:
                for dy in grid_vals:
                    shifted = base_rotated + np.array([dx, dy])
                    score = _median_min_dist(shifted)
                    
                    if score < best[0]:
                        best = (score, deg, fx, fy, float(dx), float(dy))

    # 6. Fine local refinement around the best coarse translation.
    refine_step_m = min(1.0, float(step_size_m))
    if refine_step_m > 0.0 and refine_step_m < float(step_size_m):
        refine_vals = np.arange(-float(step_size_m), float(step_size_m) + 0.1, refine_step_m)

        fx = bool(best[2])
        fy = bool(best[3])
        base_flipped = xy.copy()
        if fx:
            base_flipped[:, 0] *= -1
        if fy:
            base_flipped[:, 1] *= -1

        rad = math.radians(float(best[1]))
        c, s = math.cos(rad), math.sin(rad)
        rot_mat = np.array([[c, -s], [s, c]])
        base_rotated = base_flipped @ rot_mat.T

        best_dx = float(best[4])
        best_dy = float(best[5])
        for ddx in refine_vals:
            for ddy in refine_vals:
                dx = best_dx + float(ddx)
                dy = best_dy + float(ddy)
                shifted = base_rotated + np.array([dx, dy])
                score = _median_min_dist(shifted)
                if score < best[0]:
                    best = (score, float(best[1]), fx, fy, dx, dy)

    print(f"[INFO] Found Best: Rot={best[1]}, Flip={best[2]}/{best[3]}, Offset=({best[4]:.2f}, {best[5]:.2f}) Score: {best[0]:.4f}")
    return best[1], best[2], best[3], best[4], best[5]

def apply_agent_transform_inplace(
    agent_states: np.ndarray,
    *,
    rotation_rad: float,
    flip_x: bool,
    flip_y: bool,
    dx: float = 0.0,
    dy: float = 0.0,
) -> None:
    """Apply flip/rotation/translation to agent states in-place.

    Expects agent_states rows [x,y,speed,cos(yaw),sin(yaw),length,width].
    """
    if agent_states is None or agent_states.size == 0:
        return

    if flip_x:
        agent_states[:, 0] *= -1.0
        agent_states[:, 3] *= -1.0
    if flip_y:
        agent_states[:, 1] *= -1.0
        agent_states[:, 4] *= -1.0

    if float(rotation_rad) != 0.0:
        c = math.cos(float(rotation_rad))
        s = math.sin(float(rotation_rad))
        rot = np.array([[c, -s], [s, c]], dtype=np.float64)
        agent_states[:, :2] = agent_states[:, :2] @ rot.T
        headings = agent_states[:, 3:5] @ rot.T
        agent_states[:, 3] = headings[:, 0]
        agent_states[:, 4] = headings[:, 1]

    if dx != 0.0 or dy != 0.0:
        agent_states[:, 0] += float(dx)
        agent_states[:, 1] += float(dy)


def push_parked_vehicles_to_shoulder_inplace(
    agent_states: np.ndarray,
    agent_types: np.ndarray,
    road_points: np.ndarray,
    *,
    speed_thresh: float = 0.35,
    lane_half_width_m: float = 1.8,
    shoulder_extra_m: float = 0.8,
    max_snap_dist_m: float = 10.0,
    align_heading: bool = False,
) -> None:
    """
    Move parked vehicles laterally to the nearest lane shoulder (in-place).

    Expected:
      - `agent_states`: [N, >=7] with [x,y,speed,cos(yaw),sin(yaw),...]
      - `agent_types`: one-hot [N,3] where vehicle is class 0
      - `road_points`: [L,P,2] centered lane polylines
    """
    if (
        agent_states is None
        or agent_types is None
        or road_points is None
        or np.asarray(agent_states).size == 0
        or np.asarray(agent_types).size == 0
        or np.asarray(road_points).size == 0
    ):
        return

    if agent_states.ndim != 2 or agent_states.shape[1] < 5:
        return
    if road_points.ndim != 3 or road_points.shape[-1] < 2 or road_points.shape[1] < 2:
        return

    type_labels = np.argmax(agent_types, axis=1) if agent_types.ndim == 2 else np.asarray(agent_types).reshape(-1)
    seg_a = road_points[:, :-1, :2].reshape(-1, 2).astype(np.float64, copy=False)
    seg_b = road_points[:, 1:, :2].reshape(-1, 2).astype(np.float64, copy=False)

    seg_ab = seg_b - seg_a
    seg_ab2 = np.sum(seg_ab * seg_ab, axis=1)
    seg_ab2 = np.maximum(seg_ab2, 1e-12)

    offset = float(lane_half_width_m) + float(shoulder_extra_m)
    max_d2 = float(max_snap_dist_m) ** 2

    for i in range(agent_states.shape[0]):
        is_vehicle = int(type_labels[i]) == 0
        is_parked = float(agent_states[i, 2]) <= float(speed_thresh)
        if not (is_vehicle and is_parked):
            continue

        p = agent_states[i, :2].astype(np.float64, copy=False)
        ap = p[None, :] - seg_a
        t = np.sum(ap * seg_ab, axis=1) / seg_ab2
        t = np.clip(t, 0.0, 1.0)
        proj = seg_a + seg_ab * t[:, None]

        d = proj - p[None, :]
        d2 = np.sum(d * d, axis=1)
        j = int(np.argmin(d2))
        if float(d2[j]) > max_d2:
            continue

        tangent = seg_ab[j]
        tn = float(np.linalg.norm(tangent))
        if tn < 1e-9:
            continue
        tangent = tangent / tn

        # Keep tangent direction consistent with current heading if available.
        if bool(align_heading):
            h = agent_states[i, 3:5].astype(np.float64, copy=False)
            hn = float(np.linalg.norm(h))
            if hn > 1e-6:
                h = h / hn
                if float(np.dot(h, tangent)) < 0.0:
                    tangent = -tangent

        # Lateral outward normal
        n = np.array([-tangent[1], tangent[0]], dtype=np.float64)
        if float(np.dot(n, proj[j])) < 0.0:
            n = -n

        new_xy = proj[j] + offset * n
        agent_states[i, 0] = float(new_xy[0])
        agent_states[i, 1] = float(new_xy[1])

        if bool(align_heading):
            agent_states[i, 3] = float(tangent[0])
            agent_states[i, 4] = float(tangent[1])
