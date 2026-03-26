from __future__ import annotations

import math
from typing import TYPE_CHECKING
from typing import Optional

import numpy as np
import torch

if TYPE_CHECKING:
    import pandas as pd


# IMPORTANT: Match cfgs.config.LANE_CONNECTION_TYPES_WAYMO ordering.
# Defines a 6-way one-hot for lane-lane relationships.
LANE_CONN_WAYMO = {
    "none": 0,  # relation unknown
    "pred": 1,
    "succ": 2,
    "left": 3,
    "right": 4,
    "self": 5,
}

# Defines a 4-way one-hot for lane types.
LANE_TYPE = {
    "lane": 0,
    "green_light": 1,
    "red_light": 2,
    "yellow_light": 3,
}


def onehot6_waymo(label: str) -> np.ndarray:
    """Convert lane-to-lane relationship label into fixed-length 6D one-hot."""
    v = np.zeros(6, dtype=np.float64)
    v[LANE_CONN_WAYMO[label]] = 1.0
    return v


def onehot_lane_type(label: str) -> np.ndarray:
    """Convert a lane / traffic-light state label into a fixed-length one-hot."""
    v = np.zeros(len(LANE_TYPE), dtype=np.float64)
    v[LANE_TYPE[label]] = 1.0
    return v


def onehot4(label: str) -> np.ndarray:
    """Explicit 4-way lane-type encoding used by the SiND pipeline."""
    return onehot_lane_type(label)


def onehot3(label: str) -> np.ndarray:
    """Backward-compatible alias for older scripts; now returns 4D lane types."""
    return onehot_lane_type(label)


def full_edge_index(n_src: int, n_dst: int) -> torch.Tensor:
    """Return complete bipartite edge index (2, n_src*n_dst) as torch tensor."""
    src = np.repeat(np.arange(n_src, dtype=np.int64), n_dst)
    dst = np.tile(np.arange(n_dst, dtype=np.int64), n_src)
    return torch.from_numpy(np.stack([src, dst], axis=0))


def build_lane_lane_types(road_points: np.ndarray, succ_thresh: float = 2.5) -> np.ndarray:
    """Create road_connection_types of shape (L*L, 6) for every ordered pair (i -> j).

    road_points: (L,20,2)
    Output: (L*L, 6) one-hot type per ordered pair (i->j)

    We use: self, succ (end_i near start_j), pred (start_i near end_j), else none.
    left/right initially set to none (can be added later).
    """
    if road_points is None:
        road_points = np.zeros((0, 20, 2), dtype=np.float64)

    L = int(road_points.shape[0])
    if L == 0:
        return np.zeros((0, 6), dtype=np.float64)

    starts = road_points[:, 0, :]
    ends = road_points[:, -1, :]

    types = np.zeros((L * L, 6), dtype=np.float64)
    idx = 0
    for i in range(L):
        for j in range(L):
            if i == j:
                types[idx] = onehot6_waymo("self")
            else:
                d_succ = float(np.linalg.norm(ends[i] - starts[j]))
                d_pred = float(np.linalg.norm(starts[i] - ends[j]))
                if d_pred < succ_thresh:
                    types[idx] = onehot6_waymo("pred")
                elif d_succ < succ_thresh:
                    types[idx] = onehot6_waymo("succ")
                else:
                    types[idx] = onehot6_waymo("none")
            idx += 1
    return types


def build_agents_at_frame(
    veh_df: "pd.DataFrame",
    ped_df: "pd.DataFrame",
    frame_id: int,
    max_agents: int = 64,
    max_dist: float = 120.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build per-frame agent states and types.

    agent_states rows: [x,y,speed,cos(yaw),sin(yaw),length,width]
    agent_types rows:  one-hot [vehicle, pedestrian, cyclist]
    """
    v = veh_df[veh_df["frame_id"] == frame_id]
    p = ped_df[ped_df["frame_id"] == frame_id]

    agents: list[list[float]] = []
    types: list[np.ndarray] = []

    def veh_onehot(agent_type_val) -> np.ndarray:
        s = str(agent_type_val).lower()
        if "bicy" in s or "motor" in s or "cycle" in s:
            return np.array([0.0, 0.0, 1.0], dtype=np.float64)
        return np.array([1.0, 0.0, 0.0], dtype=np.float64)

    for _, r in v.iterrows():
        x, y = float(r["x"]), float(r["y"])
        vx, vy = float(r.get("vx", 0.0)), float(r.get("vy", 0.0))

        yaw_val = r.get("heading_rad", None)
        if yaw_val is None:
            yaw_val = r.get("yaw_rad", 0.0)
        try:
            yaw = float(yaw_val)
        except Exception:
            yaw = 0.0

        if (abs(vx) + abs(vy)) > 1e-3:
            yaw = math.atan2(vy, vx)

        length = float(r.get("length", 4.5))
        width = float(r.get("width", 1.8))
        speed = math.hypot(vx, vy)
        cos_yaw = math.cos(yaw)
        sin_yaw = math.sin(yaw)
        agents.append([x, y, speed, cos_yaw, sin_yaw, length, width])
        types.append(veh_onehot(r.get("agent_type", "vehicle")))

    for _, r in p.iterrows():
        x, y = float(r["x"]), float(r["y"])
        vx, vy = float(r.get("vx", 0.0)), float(r.get("vy", 0.0))
        yaw = math.atan2(vy, vx) if (abs(vx) + abs(vy)) > 1e-6 else 0.0

        speed = math.hypot(vx, vy)
        cos_yaw = math.cos(yaw)
        sin_yaw = math.sin(yaw)

        length, width = 0.7, 0.7
        agents.append([x, y, speed, cos_yaw, sin_yaw, length, width])
        types.append(np.array([0.0, 1.0, 0.0], dtype=np.float64))

    if len(agents) == 0:
        return np.zeros((0, 7), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)

    A = np.array(agents, dtype=np.float64)
    T = np.stack(types, axis=0).astype(np.float64)

    center = A[:, :2].mean(axis=0)
    dist = np.linalg.norm(A[:, :2] - center[None, :], axis=1)
    keep = np.argsort(dist)
    keep = [int(i) for i in keep if float(dist[int(i)]) <= float(max_dist)][: int(max_agents)]
    A = A[keep]
    T = T[keep]

    veh_mask = T[:, 0] > 0.5
    if bool(veh_mask.any()):
        cand = np.where(veh_mask)[0]
        ego = int(cand[np.argmin(np.linalg.norm(A[cand, :2] - center[None, :], axis=1))])
    else:
        ego = int(np.argmin(np.linalg.norm(A[:, :2] - center[None, :], axis=1)))

    if ego != 0:
        A[[0, ego]] = A[[ego, 0]]
        T[[0, ego]] = T[[ego, 0]]

    return A, T
