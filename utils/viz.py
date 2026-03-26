import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.transforms as transforms
import os
from utils.geometry import *
import math
from cfgs.config import LANE_CONNECTION_TYPES_WAYMO, LANE_CONNECTION_TYPES_NUPLAN
try:
    from moviepy.editor import ImageSequenceClip  # MoviePy < 2.0
except ImportError:
    try:
        from moviepy import ImageSequenceClip     # MoviePy >= 2.0
    except ImportError:
        ImageSequenceClip = None

try:
    import wandb
except Exception:  # optional dependency
    wandb = None


def _as_lane_type_labels(lane_types):
    if lane_types is None:
        return None
    arr = np.asarray(lane_types)
    if arr.ndim == 2:
        return np.argmax(arr, axis=-1)
    return arr


def _as_agent_type_labels(agent_types):
    if agent_types is None:
        return None
    arr = np.asarray(agent_types)
    if arr.ndim == 2:
        return np.argmax(arr, axis=-1)
    return arr


def _lane_type_color(lane_type_i):
    if lane_type_i == 1:
        return 'green'
    if lane_type_i == 2:
        return 'red'
    if lane_type_i == 3:
        return '#e6b800'
    return '#7f7f7f'


def _last_valid_point_xy(polyline_xy: np.ndarray, eps: float = 1e-3):
    if polyline_xy is None or polyline_xy.size == 0:
        return None
    d = np.linalg.norm(polyline_xy, axis=-1)
    valid = np.where(d > eps)[0]
    if valid.size == 0:
        return None
    return polyline_xy[int(valid[-1])]


def _draw_traffic_light_marker(ax, x: float, y: float, color: str, size: float, zorder: int):
    # black housing
    ax.scatter(
        [x],
        [y],
        s=size * 1.8,
        c='black',
        marker='s',
        linewidths=0.0,
        zorder=zorder,
    )
    # colored bulb
    ax.scatter(
        [x],
        [y],
        s=size,
        c=color,
        marker='o',
        edgecolors='white',
        linewidths=0.5,
        zorder=zorder + 1,
    )


def _snap_xy_to_base_lanes(
    xy: np.ndarray,
    road_points: np.ndarray,
    lane_type_labels: np.ndarray,
    max_snap_dist_m: float = 12.0,
):
    """Snap a point to the nearest base-lane centerline point.

    This is purely for visualization. Lanelet2 traffic-light geometries may represent
    signal heads/poles, which can be offset from the lane stopline.
    """
    if xy is None:
        return None
    if road_points is None or np.asarray(road_points).size == 0:
        return None
    if lane_type_labels is None:
        return None

    xy = np.asarray(xy, dtype=np.float64).reshape(2)
    base_mask = (np.asarray(lane_type_labels).astype(np.int64) == 0)
    if not np.any(base_mask):
        return None

    base_lanes = np.asarray(road_points, dtype=np.float64)[base_mask, :, :2]
    if base_lanes.size == 0:
        return None

    def closest_point_on_polyline(p: np.ndarray, poly: np.ndarray):
        poly = np.asarray(poly, dtype=np.float64)
        if poly.ndim != 2 or poly.shape[0] < 2:
            return None, None, float("inf")
        a = poly[:-1]
        b = poly[1:]
        ab = b - a
        ap = p[None, :] - a
        denom = (ab[:, 0] ** 2 + ab[:, 1] ** 2)
        denom = np.where(denom < 1e-12, 1e-12, denom)
        t = (ap[:, 0] * ab[:, 0] + ap[:, 1] * ab[:, 1]) / denom
        t = np.clip(t, 0.0, 1.0)
        proj = a + ab * t[:, None]
        d = np.linalg.norm(proj - p[None, :], axis=1)
        j = int(np.argmin(d))
        tangent = ab[j]
        return proj[j], tangent, float(d[j])

    best_xy = None
    best_tangent = None
    best_d = float("inf")
    for poly in base_lanes:
        proj, tangent, d = closest_point_on_polyline(xy, poly)
        if proj is None:
            continue
        if d < best_d:
            best_d = d
            best_xy = proj
            best_tangent = tangent

    if best_xy is None or best_d > float(max_snap_dist_m) or best_tangent is None:
        return None

    # Return both snapped point and lane tangent (unit).
    t = np.asarray(best_tangent, dtype=np.float64).reshape(2)
    n = float(np.linalg.norm(t))
    if not np.isfinite(n) or n < 1e-9:
        return None
    t = t / n
    return np.asarray(best_xy, dtype=np.float64), t


def _aligned_tl_polyline(snapped_xy: np.ndarray, tangent_unit: np.ndarray, length_m: float = 8.0, n: int = 20):
    """Create a short TL polyline across the lane (perpendicular to tangent)."""
    snapped_xy = np.asarray(snapped_xy, dtype=np.float64).reshape(2)
    t = np.asarray(tangent_unit, dtype=np.float64).reshape(2)
    # Use the normal direction so the segment draws "across" the lane.
    t = np.array([-t[1], t[0]], dtype=np.float64)
    nn = float(np.linalg.norm(t))
    if not np.isfinite(nn) or nn < 1e-9:
        return np.repeat(snapped_xy[None, :], int(n), axis=0)
    t = t / nn
    half = 0.5 * float(length_m)
    a = snapped_xy - half * t
    b = snapped_xy + half * t
    ts = np.linspace(0.0, 1.0, int(n))
    return (a[None, :] * (1.0 - ts)[:, None]) + (b[None, :] * ts[:, None])


def _polyline_length_xy(polyline_xy: np.ndarray) -> float:
    poly = np.asarray(polyline_xy, dtype=np.float64)
    if poly.ndim != 2 or poly.shape[0] < 2:
        return 0.0
    diffs = poly[1:] - poly[:-1]
    return float(np.sum(np.linalg.norm(diffs, axis=-1)))


def _lane_state_overlay_anchor(lane_xy: np.ndarray):
    lane = np.asarray(lane_xy, dtype=np.float64)
    finite = np.isfinite(lane).all(axis=1)
    lane = lane[finite]
    if lane.shape[0] < 2:
        return None

    if float(np.linalg.norm(lane[0])) <= float(np.linalg.norm(lane[-1])):
        anchor = lane[0]
        tangent = lane[1] - lane[0]
    else:
        anchor = lane[-1]
        tangent = lane[-1] - lane[-2]

    tn = float(np.linalg.norm(tangent))
    if not np.isfinite(tn) or tn < 1e-9:
        return None
    return np.asarray(anchor, dtype=np.float64), tangent / tn

def plot_scene(
        agent_states, 
        road_points, 
        agent_types, 
        lane_types, 
        name, 
        save_dir, 
        return_fig=False,
        tile_occupancy=None,
        adaptive_limits=False,
        route=None,
        allow_legacy_tl_segments=True):
    """Plots a scene with lanes and agents."""

    # Create a figure and axes
    fig, ax = plt.subplots()

    if adaptive_limits:
        # Prefer occupancy tiles if provided; otherwise fall back to road + agent extents.
        if tile_occupancy is not None:
            x_min, x_max, y_min, y_max = np.inf, -np.inf, np.inf, -np.inf
            for tile_corners in tile_occupancy:
                x_min = min(x_min, tile_corners[:, 0].min())
                x_max = max(x_max, tile_corners[:, 0].max())
                y_min = min(y_min, tile_corners[:, 1].min())
                y_max = max(y_max, tile_corners[:, 1].max())
        else:
            rp = np.asarray(road_points)[:, :, :2] if road_points is not None else np.zeros((0, 2), dtype=np.float64)
            ap = np.asarray(agent_states)[:, :2] if agent_states is not None else np.zeros((0, 2), dtype=np.float64)
            pts = []
            if rp.size > 0:
                pts.append(rp.reshape(-1, 2))
            if ap.size > 0:
                pts.append(ap.reshape(-1, 2))
            if len(pts) == 0:
                x_min, x_max, y_min, y_max = -32, 32, -32, 32
            else:
                allp = np.concatenate(pts, axis=0)
                finite = np.isfinite(allp).all(axis=1)
                allp = allp[finite]
                if allp.size == 0:
                    x_min, x_max, y_min, y_max = -32, 32, -32, 32
                else:
                    x_min = float(allp[:, 0].min())
                    x_max = float(allp[:, 0].max())
                    y_min = float(allp[:, 1].min())
                    y_max = float(allp[:, 1].max())
                    pad = 5.0
                    x_min -= pad
                    x_max += pad
                    y_min -= pad
                    y_max += pad
    else:
        x_max = 32 
        x_min = -32
        y_max = 32 
        y_min = -32

    x_range = x_max - x_min
    y_range = y_max - y_min
    scale_factor = max(x_range, y_range) / 64  # Scale based on 64m x 64m reference
    base_linewidth = 1.2 / scale_factor
    # Slightly wider lane body to reduce apparent gaps between adjacent lanes.
    road_width = 24 / scale_factor
    road_edge_width = road_width + (1.5 / scale_factor)
    scatter_size = 6 / (scale_factor ** 2)
    bbox_linewidth = 0.35 / scale_factor
    heading_linewidth = 0.3 / scale_factor
    route_linewidth = 1.5 / scale_factor

    agent_type_labels = _as_agent_type_labels(agent_types)
    lane_type_labels = _as_lane_type_labels(lane_types)

    ct = 0
    for i in range(len(road_points)):
        lane_type_i = None
        if lane_type_labels is not None and i < len(lane_type_labels):
            lane_type_i = int(lane_type_labels[i])

        lane = road_points[i, :, :2]
        lane_len = _polyline_length_xy(lane)
        is_legacy_tl_segment = (
            allow_legacy_tl_segments
            and lane_type_i is not None
            and lane_type_i != 0
            and lane_len <= 12.0
        )

        if lane_type_i is None or lane_type_i == 0 or not is_legacy_tl_segment:
            color = '#7f7f7f'
            linestyle = (0, (6, 4))
            zorder = 2
        else:
            color = _lane_type_color(lane_type_i)
            linestyle = (0, (6, 4))
            zorder = 3

        # For traffic-light segments, optionally translate the short polyline so its endpoint
        # sits on the nearest base-lane centerline (better visual association with the lane).
        lane_plot = lane
        tl_marker_xy = None
        if is_legacy_tl_segment:
            xy_end = _last_valid_point_xy(lane)
            snap_out = _snap_xy_to_base_lanes(
                xy_end,
                road_points=road_points,
                lane_type_labels=lane_type_labels,
                max_snap_dist_m=12.0,
            )
            if snap_out is not None and xy_end is not None:
                snapped_xy, tangent_unit = snap_out
                lane_plot = _aligned_tl_polyline(snapped_xy, tangent_unit, length_m=8.0, n=lane.shape[0])
                tl_marker_xy = np.asarray(snapped_xy, dtype=np.float64)

        ax.plot(
            lane_plot[:, 0],
            lane_plot[:, 1],
            color=color,
            linewidth=base_linewidth,
            linestyle=linestyle,
            dash_capstyle='butt',
            zorder=zorder,
        )
        ct += 1
        
        # Road width
        draw_road_width = lane_type_i is None or lane_type_i == 0 or not is_legacy_tl_segment
        
        if draw_road_width:
            # Draw soft road edge + fill to make neighboring lanes visually clearer.
            ax.plot(
                lane_plot[:, 0],
                lane_plot[:, 1],
                color="#c7c7c7",
                linewidth=road_edge_width,
                linestyle="solid",
                solid_capstyle="butt",
                solid_joinstyle="miter",
                zorder=zorder - 2,
            )
            ax.plot(
                lane_plot[:, 0],
                lane_plot[:, 1],
                color="#d4d4d4",
                linewidth=road_width,
                linestyle="solid",
                solid_capstyle="butt",
                solid_joinstyle="miter",
                zorder=zorder - 1,
            )

        # Lane end points intentionally omitted for cleaner lane rendering.

        # Traffic-light visualization:
        # - legacy mode: short TL polylines stored as their own "lanes"
        # - lane-attribute mode: keep full lane geometry and overlay a stopline marker
        if lane_type_i is not None and lane_type_i != 0:
            xy = tl_marker_xy
            if xy is None and not is_legacy_tl_segment:
                anchor = _lane_state_overlay_anchor(lane_plot)
                if anchor is not None:
                    xy, tangent_unit = anchor
                    overlay = _aligned_tl_polyline(xy, tangent_unit, length_m=8.0, n=lane.shape[0])
                    tl_color = _lane_type_color(lane_type_i)
                    ax.plot(
                        overlay[:, 0],
                        overlay[:, 1],
                        color=tl_color,
                        linewidth=base_linewidth * 1.2,
                        linestyle=(0, (6, 4)),
                        dash_capstyle='butt',
                        zorder=4,
                    )
                    tl_marker_xy = np.asarray(xy, dtype=np.float64)
            if xy is None:
                xy = _last_valid_point_xy(lane_plot)
            if xy is not None:
                _draw_traffic_light_marker(
                    ax,
                    float(xy[0]),
                    float(xy[1]),
                    color=_lane_type_color(lane_type_i),
                    size=scatter_size * 6,
                    zorder=zorder + 2,
                )

        # Lane annotations (for debugging)
        # label_idx = len(lane) // 2
        # ax.annotate(i, (lane[label_idx, 0], lane[label_idx, 1]), zorder=20, fontsize=1)

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_aspect('equal', adjustable='box')
    ax.axis('off')

    # Plot route
    if route is not None:
        ax.plot(route[:, 0], route[:, 1], color='red', linestyle='solid', zorder=5, linewidth=route_linewidth)

    alpha = 1.0
    edgecolor = 'black'
    #Precalculate flat road point for fast distacne checking
    # --- 1. PRE-CALCULATION (Insert before the loop) ---
    # Flatten road points to (N, 2) for fast distance checking
    if road_points is not None and len(road_points) > 0:
        flat_road = np.asarray(road_points).reshape(-1, 2)
    else:
        flat_road = None

    # --- 2. START OF AGENT LOOP ---
    for a in range(len(agent_states)):
        # Calculate 'Ghost' status (Parked & Far from lane)
        is_off_road = False
        if flat_road is not None:
            # Distance from agent center to nearest road point
            # (Using squared distance first is faster, but norm is clearer)
            dists = np.linalg.norm(flat_road - agent_states[a, :2], axis=1)
            dist_to_lane = np.min(dists)
            
            speed = agent_states[a, 2]
            # If > 3.0m from lane AND stopped, treat as parked off-road
            if dist_to_lane > 3.0 and speed < 0.5:
                is_off_road = True

        # --- STYLE SELECTION ---
        # Default styling
        alpha = 1.0 
        zord = 4
        edgecolor = 'black'

        if is_off_road:
            # GHOST STYLE: Faint Grey/Purple, Transparent, Behind traffic
            color = '#bdbdbd'  # Grey
            alpha = 0.3        # Very transparent
            zord = 2           # Draw behind active cars
            edgecolor = 'none' # Remove outline to reduce clutter
            
        elif agent_type_labels[a] == 0: # Vehicles (Active)
            color = '#de5959' if (a == 0) else '#87b3e6' # Red for Ego, Blue for others
        elif agent_type_labels[a] == 1: # Pedestrians
            color = '#bea9f5' # Light purple
        elif agent_type_labels[a] == 2: # Immobile objects
            color = 'green' if lane_types is None else 'grey' 
        else:
            color = 'grey'

        # Draw bounding boxes
        length = agent_states[a, 5]
        width = agent_states[a, 6]
        bbox_x_min = agent_states[a, 0] - width / 2
        bbox_y_min = agent_states[a, 1] - length / 2
        
        rectangle = mpatches.FancyBboxPatch(
            (bbox_x_min, bbox_y_min),
            width, length,
            ec=edgecolor, fc=color,
            linewidth=bbox_linewidth, alpha=alpha,
            boxstyle=mpatches.BoxStyle("Round", pad=0.3),
            zorder=zord
        )

        # Calculate rotation angle
        cos_theta = agent_states[a, 3]
        sin_theta = agent_states[a, 4]
        theta = np.arctan2(sin_theta, cos_theta)
        rotation = transforms.Affine2D().rotate_deg_around(
            agent_states[a, 0], agent_states[a, 1], np.degrees(theta) - 90
        ) + ax.transData

        # Apply rotation to the rectangle
        rectangle.set_transform(rotation)
        ax.add_patch(rectangle)

        # --- HEADING LINE LOGIC ---
        if lane_types is None:
            plot_heading_line = True 
        else:
            # Only plot heading for active Vehicles/Peds (NOT static objects, NOT ghosts)
            plot_heading_line = (agent_type_labels[a] in [0, 1]) and (not is_off_road)
        
        if plot_heading_line:
            # Draw heading line
            heading_length = length / 2 + 1.5
            vehicle_center = agent_states[a, :2]
            line_end_x = vehicle_center[0] + heading_length * math.cos(theta)
            line_end_y = vehicle_center[1] + heading_length * math.sin(theta)
            ax.plot(
                [vehicle_center[0], line_end_x],
                [vehicle_center[1], line_end_y],
                color='black',
                alpha=0.5,
                linewidth=heading_linewidth,
                zorder=zord+1
            )
    # Create the save directory if it doesn't exist
    if not os.path.exists(save_dir):
        os.makedirs(save_dir, exist_ok=True)

    if return_fig:
        # Return the figure object for logging
        return fig
    else:
        plt.margins(0)  # Remove margins
        ax.margins(0)  # Ensure no margins in axes
        # plt.subplots_adjust(left=0, right=1, top=1, bottom=0)  # Fill the entire figure canvas
        
        # Save the figure without margins
        fig.savefig(
            os.path.join(save_dir, name),
            dpi=1000,
            bbox_inches='tight',
            pad_inches=0
        )
        plt.close(fig)
        return None


def plot_lane_graph(
        road_points, 
        lane_conn, 
        edge_index_lane_to_lane, 
        lane_conn_type, 
        name, 
        save_dir, 
        return_fig=False):
    """
    Plots a lane graph with road points and semantic connections between lanes."""
    
    # Create a figure and axes
    fig, ax = plt.subplots()

    ct = 0
    for i in range(len(road_points)):
        lane = road_points[i, :, :2]
        
        ax.plot(lane[:, 0], lane[:, 1], color='black', linewidth=1.5)
        ct += 1

        label_idx = len(lane) // 2
        ax.annotate(
            str(i),
            (lane[label_idx, 0], lane[label_idx, 1]),
            zorder=5,
            fontsize=5
        )

    for j in range(lane_conn.shape[0]):
        if lane_conn[j, lane_conn_type] == 1:
            src_idx = edge_index_lane_to_lane[0, j]
            dest_idx = edge_index_lane_to_lane[1, j]
            
            lane_src = road_points[src_idx, :, :2]
            lane_dest = road_points[dest_idx, :, :2]
            src_pos = lane_src[10, :2]
            dest_pos = lane_dest[10, :2]

            if lane_conn.shape[1] == 6:
                edge_color = 'purple'
                if lane_conn[j, 2] == 1:
                    edge_color = 'red'
                elif lane_conn[j, 3] == 1:
                    edge_color = 'green'
                elif lane_conn[j, 4] == 1:
                    edge_color = 'blue'
            else:
                if lane_conn[j, 1] == 1:
                    edge_color = 'red'
                elif lane_conn[j, 2] == 1:
                    edge_color = 'green'

            ax.arrow(
                src_pos[0], src_pos[1],
                dest_pos[0] - src_pos[0], dest_pos[1] - src_pos[1],
                length_includes_head=True,
                head_width=1, head_length=1,
                zorder=10, color=edge_color
            )

    # Adjust plot settings if needed
    ax.set_aspect('equal', adjustable='box')

    if not os.path.exists(save_dir):
        os.makedirs(save_dir, exist_ok=True)

    if return_fig:
        # Return the figure object for logging
        return fig
    else:
        # Save the figure to disk and close it
        fig.savefig(os.path.join(save_dir, name), dpi=1000)
        plt.close(fig)
        return None
    

def visualize_batch(num_samples, 
                    agent_samples, 
                    lane_samples, 
                    agent_types, 
                    lane_types,
                    lane_conn_samples, 
                    data, 
                    save_dir,
                    epoch,
                    batch_idx,
                    save_wandb=False,
                    visualize_lane_graph=False,
                    unnormalize_cfg=None,
                    sample_file_names=None):
    """ Visualize samples from the batch."""

    if lane_conn_samples.shape[-1] == 4:
        LANE_CONNECTION_TYPES = LANE_CONNECTION_TYPES_NUPLAN
    else:
        LANE_CONNECTION_TYPES = LANE_CONNECTION_TYPES_WAYMO

    agent_samples = agent_samples.detach().cpu().numpy()
    lane_samples = lane_samples.detach().cpu().numpy()
    agent_types = agent_types.detach().cpu().numpy()
    if lane_types is not None:
        lane_types = lane_types.detach().cpu().numpy()
    lane_conn_samples = lane_conn_samples.detach().cpu().numpy()
    
    # pyg data structures for indexing
    lane_batch = data['lane'].batch
    lane_row = data['lane', 'to', 'lane'].edge_index[0]
    lane_conn_batch = lane_batch[lane_row]
    edge_index_l2l = data['lane', 'to', 'lane'].edge_index
    lane_conn_batch = lane_conn_batch.cpu().numpy()
    agent_batch = data['agent'].batch.cpu().numpy()
    lane_batch = data['lane'].batch.cpu().numpy()
    gt_agent_types = None
    if 'type' in data['agent'] and data['agent'].type is not None:
        gt_agent_types = data['agent'].type.detach().cpu().numpy()
    gt_lane_types = None
    if 'type' in data['lane'] and data['lane'].type is not None:
        gt_lane_types = data['lane'].type.detach().cpu().numpy()

    gt_agent_states = data['agent'].x.detach().cpu().clone()
    gt_lane_states = data['lane'].x.detach().cpu().clone()
    if unnormalize_cfg is not None:
        # Lazy import to keep standalone plotting utilities free of torch/pyg deps.
        from utils.data_helpers import unnormalize_scene
        gt_agent_states, gt_lane_states = unnormalize_scene(
            gt_agent_states,
            gt_lane_states,
            **unnormalize_cfg,
        )
    gt_agent_states = gt_agent_states.numpy()
    gt_lane_states = gt_lane_states.numpy()
    use_new_lane_type_viz = False
    if gt_lane_types is not None and getattr(gt_lane_types, 'ndim', 0) == 2 and gt_lane_types.shape[-1] >= 4:
        use_new_lane_type_viz = True
    if lane_types is not None and getattr(lane_types, 'ndim', 0) == 2 and lane_types.shape[-1] >= 4:
        use_new_lane_type_viz = True
    allow_legacy_tl_segments = not use_new_lane_type_viz

    images_to_log = {}
    for i in range(num_samples):
        if sample_file_names is not None and i < len(sample_file_names) and sample_file_names[i]:
            stem = os.path.splitext(os.path.basename(sample_file_names[i]))[0]
        else:
            stem = f'epoch_{epoch}_batch_{batch_idx}_sample_{i}'

        # plot the scene
        scene_i_gt_agents = gt_agent_states[agent_batch == i]
        scene_i_gt_lanes = gt_lane_states[lane_batch == i]
        if gt_agent_types is not None:
            scene_i_gt_agent_types = gt_agent_types[agent_batch == i]
        else:
            scene_i_gt_agent_types = None
        if gt_lane_types is not None:
            scene_i_gt_lane_types = gt_lane_types[lane_batch == i]
        else:
            scene_i_gt_lane_types = None

        scene_i_agents = agent_samples[agent_batch == i]
        scene_i_lanes = lane_samples[lane_batch == i]
        scene_i_agent_types = agent_types[agent_batch == i]
        if lane_types is not None:
            scene_i_lane_types = lane_types[lane_batch == i]
        else:
            scene_i_lane_types = None

        input_name = f'input_{stem}.png'
        recon_name = f'recon_{stem}.png'

        fig = plot_scene(
            scene_i_gt_agents,
            scene_i_gt_lanes,
            scene_i_gt_agent_types,
            scene_i_gt_lane_types,
            name=input_name,
            save_dir=save_dir,
            return_fig=save_wandb,
            allow_legacy_tl_segments=allow_legacy_tl_segments)
        if save_wandb:
            if wandb is None:
                raise ImportError("wandb is required for save_wandb=True, but it is not installed")
            images_to_log[f'scene_plot/input_{stem}'] = wandb.Image(fig)
            plt.close(fig)

        fig = plot_scene(
            scene_i_agents, 
            scene_i_lanes, 
            scene_i_agent_types, 
            scene_i_lane_types,
            name=recon_name,
            save_dir=save_dir,
            return_fig=save_wandb,
            allow_legacy_tl_segments=allow_legacy_tl_segments)
        if save_wandb:
            if wandb is None:
                raise ImportError("wandb is required for save_wandb=True, but it is not installed")
            images_to_log[f'scene_plot/recon_{stem}'] = wandb.Image(fig)
            plt.close(fig)

        # plot the lane graph for each edge type
        if visualize_lane_graph:
            scene_i_lane_conns = lane_conn_samples[lane_conn_batch == i]
            shift = np.where(lane_batch == i)[0].min()
            edge_index_i_l2l = edge_index_l2l[:, lane_conn_batch == i].cpu().numpy() - shift
            # {"none": 0, "pred": 1, "succ": 2, "self": 3} (no left/right connections)
            if lane_conn_samples.shape[-1] == 4:
                edge_type_list = [LANE_CONNECTION_TYPES['pred'], LANE_CONNECTION_TYPES['succ']]
            else:
                edge_type_list = [LANE_CONNECTION_TYPES['pred'], LANE_CONNECTION_TYPES['succ'],
                                LANE_CONNECTION_TYPES['left'], LANE_CONNECTION_TYPES['right']]

            for typ in edge_type_list:
                fig = plot_lane_graph(
                    scene_i_lanes, 
                    scene_i_lane_conns, 
                    edge_index_i_l2l, 
                    typ, 
                    name=f'{stem}_lanegraph_{typ}.png',
                    save_dir=save_dir,
                    return_fig=save_wandb)
                if save_wandb:
                    if wandb is None:
                        raise ImportError("wandb is required for save_wandb=True, but it is not installed")
                    images_to_log[f'lane_graph/{stem}_type_{typ}'] = wandb.Image(fig)
                    plt.close(fig)
    
    # Log all images at once
    if save_wandb:
        return images_to_log
    else:
        return None


def plot_k_disks_vocabulary(V, png_path, dpi=1000):
    plt.figure(figsize=(18, 3))
    plt.ylim(-0.25, 0.25)
    for state in V:
        plt.scatter(state[0], state[1], s=1, color='blue')
        arrow_length = 0.08  # Define length of arrows
        dx = arrow_length * np.cos(state[2])  # Change in x
        dy = arrow_length * np.sin(state[2])  # Change in y
        plt.plot([state[0], state[0] + dx], [state[1], state[1] + dy], linewidth=0.5, color="black")
    plt.savefig(png_path, dpi=dpi)
    plt.clf()


def render_state(
        agent_states, 
        agent_types, 
        route, 
        lanes, 
        lanes_mask, 
        t, 
        name, 
        movie_path='video_frames', 
    lightweight=False,
    lane_types=None,
    ):
    """ Renders the current state of the simulation and saves it as a PNG image."""
    png_dir = f'{movie_path}/{name}'
    if not os.path.exists(png_dir):
        os.makedirs(png_dir, exist_ok=True)

    agent_alpha = 1.0
    agent_zord = 4
    ego_color = '#de5959'
    ego_alpha = 1.0
    ego_zord = 5

    x_min, y_min, x_max, y_max = -75, -75, 75, 75

    fig, ax = plt.subplots()
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_aspect('equal', adjustable='box')
    ax.axis('off')

    lanes = np.concatenate([lanes, lanes_mask[:, :, None]], axis=-1)

    # Plot lanes (optionally colored by lane_types).
    lane_types_arr = _as_lane_type_labels(lane_types)

    linestyle = 'dashed'
    zorder = 2
    for i, lane in enumerate(lanes):
        exists = lane[:, 2] == 1

        lane_type_i = None
        if lane_types_arr is not None and i < len(lane_types_arr):
            lane_type_i = int(lane_types_arr[i])

        if lane_type_i is None or lane_type_i == 0:
            color = 'grey'
        else:
            color = 'grey'

        plt.plot(
            lane[:, 0][exists], 
            lane[:, 1][exists], 
            color=color, 
            linewidth=1.5, 
            linestyle=linestyle, 
            zorder=zorder
        )
        plt.plot(
            lane[:, 0][exists], 
            lane[:, 1][exists], 
            color='lightgrey', 
            linewidth=20, 
            linestyle='solid', 
            zorder=zorder-1
        )
        if exists[0]:
            plt.scatter(
                lane[0, 0], 
                lane[0, 1], 
                color=color, 
                s=8, 
                zorder=zorder+1
            )
        if exists[-1]:
            plt.scatter(
                lane[-1, 0], 
                lane[-1, 1], 
                color=color, 
                s=8, 
                zorder=zorder+1
            )

        if lane_type_i is not None and lane_type_i != 0 and np.any(exists):
            lane_xy = lane[:, :2][exists]
            anchor = _lane_state_overlay_anchor(lane_xy)
            tl_color = _lane_type_color(lane_type_i)
            if anchor is not None:
                anchor_xy, tangent_unit = anchor
                overlay = _aligned_tl_polyline(anchor_xy, tangent_unit, length_m=8.0, n=max(2, lane_xy.shape[0]))
                ax.plot(
                    overlay[:, 0],
                    overlay[:, 1],
                    color=tl_color,
                    linewidth=1.8,
                    linestyle='dashed',
                    zorder=zorder + 2,
                )
                marker_xy = anchor_xy
            else:
                last_idx = np.where(exists)[0][-1]
                marker_xy = lane[last_idx, :2]
            _draw_traffic_light_marker(
                ax,
                float(marker_xy[0]),
                float(marker_xy[1]),
                color=tl_color,
                size=60,
                zorder=zorder + 2,
            )

    agent_types = np.argmax(agent_types, axis=1)
    
    # Plot agent bounding boxes and headings
    for a in range(len(agent_states)):
        if agent_states[a, -1] == 0:
            continue

        edgecolor = 'black'
        if a == len(agent_states) - 1:
            color = ego_color 
            alpha = ego_alpha 
            zord = ego_zord
        else:
            alpha = agent_alpha 
            zord = agent_zord
            
            if agent_types[a] == 1:
                color = '#87b3e6' # Light blue
            elif agent_types[a] == 2:
                color = '#bea9f5' # Light purple
            elif agent_types[a] == 3:
                color = 'grey'
            else:
                color = "grey"

        # Draw bounding boxes
        length = agent_states[a, 5] * 0.8
        width = agent_states[a, 6] * 0.8
        bbox_x_min = agent_states[a, 0] - width / 2
        bbox_y_min = agent_states[a, 1] - length / 2
        lw = 0.35 / ((x_max - x_min) / 140)
        rectangle = mpatches.FancyBboxPatch(
            (bbox_x_min, bbox_y_min), 
            width, 
            length, 
            ec=edgecolor, 
            fc=color,
            linewidth=lw, 
            alpha=alpha, 
            boxstyle=mpatches.BoxStyle("Round", pad=0.3), 
            zorder=zord
        )
        
        tr = transforms.Affine2D().rotate_deg_around(
            agent_states[a, 0], 
            agent_states[a, 1], 
            np.degrees(agent_states[a, 4]) - 90
        ) + ax.transData
        rectangle.set_transform(tr)
        ax.add_patch(rectangle)
        
        # Draw heading line
        if agent_types[a] in [1, 2]:
            heading_length = length / 2 + 1.5
            heading_angle_rad = agent_states[a, 4]
            vehicle_center = agent_states[a, :2]
            line_end_x = (vehicle_center[0] + 
                          heading_length * math.cos(heading_angle_rad))
            line_end_y = (vehicle_center[1] + 
                          heading_length * math.sin(heading_angle_rad))
            ax.plot(
                [vehicle_center[0], line_end_x], 
                [vehicle_center[1], line_end_y], 
                color='black', 
                zorder=zord+1, 
                alpha=0.25, 
                linewidth=0.3 / ((x_max - x_min) / 140))
    
    # for debugging
    # ax.annotate(a, (vehicle_center[0], vehicle_center[1]), zorder=8, fontsize=5) 
    
    if route is not None:
        plt.scatter(
            route[:, 0], 
            route[:, 1], 
            color=ego_color, 
            zorder=ego_zord, 
            s=8
        )
    plt.tight_layout()
    dpi = 100 if lightweight else 500
    plt.savefig(f'{png_dir}/frame_{t:03}.png', dpi=dpi)
    plt.close(fig)


def generate_video(name, output_dir, delete_images=False):
    """ Generates a video from a sequence of images saved in a directory."""
    if ImageSequenceClip is None:
        raise ImportError("moviepy is required to generate videos but is not installed.")

    image_folder = f'{output_dir}/{name}'
    
    # Get list of all image files in the directory
    images = [os.path.join(image_folder, img) for img in sorted(os.listdir(image_folder)) if img.endswith(".png")]
    images = [str1.replace('\n', '') for str1 in images]
    images.sort()  # Sort by filename

    # Create a video clip from the image sequence
    clip = ImageSequenceClip(images, fps=20)
    
    # Write the video file
    clip.write_videofile(f"{image_folder}.mp4", codec='libx264')

    if delete_images:
        for image in images:
            os.remove(image)
