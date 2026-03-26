#!/usr/bin/env python3

import argparse
import json
import pickle
import random
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from data_processing.sind.io_utils import read_tracks
from utils.viz import plot_scene


@dataclass
class RecordingRange:
    split: str
    city: str
    recording: str
    start_idx: int
    end_idx: int  # exclusive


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

    # Already [x,y,speed,cos,sin,length,width]
    c3 = arr[:, 3]
    c4 = arr[:, 4]
    if np.all(np.isfinite(c3)) and np.all(np.isfinite(c4)) and np.max(np.abs(c3)) <= 1.2 and np.max(np.abs(c4)) <= 1.2:
        return arr[:, :7].astype(np.float64)

    # Convert from [x,y,vx,vy,heading,length,width,(exist)]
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


def _expand_split_items(raw_latest: Path, split_file: Path) -> List[Tuple[str, str]]:
    items = [x.strip() for x in split_file.read_text().splitlines() if x.strip()]
    out: List[Tuple[str, str]] = []
    for item in items:
        if "/" in item:
            city, rec = item.split("/", 1)
            out.append((city, rec))
            continue
        city_dir = raw_latest / item
        if not city_dir.exists():
            continue
        for p in sorted(city_dir.iterdir()):
            if p.is_dir():
                veh = p / "Veh_smoothed_tracks.csv"
                ped = p / "Ped_smoothed_tracks.csv"
                if veh.exists() and ped.exists():
                    out.append((item, p.name))
    return out


def _count_frames_for_recording(rec_dir: Path, stride: int, max_scenes_per_record: int) -> int:
    veh_df = read_tracks(rec_dir / "Veh_smoothed_tracks.csv", has_leading_index_col=True)
    ped_df = read_tracks(rec_dir / "Ped_smoothed_tracks.csv", has_leading_index_col=False)
    frames = np.union1d(veh_df["frame_id"].unique(), ped_df["frame_id"].unique())
    frames = np.sort(frames.astype(int))
    frames = frames[:: max(1, int(stride))]
    frames = frames[: int(max_scenes_per_record)]
    return int(frames.size)


def _build_ranges(
    raw_latest: Path,
    splits_dir: Path,
    splits: Sequence[str],
    stride: int,
    max_scenes_per_record: int,
) -> List[RecordingRange]:
    ranges: List[RecordingRange] = []
    cursor = 0
    for split in splits:
        split_file = splits_dir / f"{split}.txt"
        if not split_file.exists():
            continue
        rec_items = _expand_split_items(raw_latest, split_file)
        for city, rec in rec_items:
            rec_dir = raw_latest / city / rec
            n = _count_frames_for_recording(rec_dir, stride=stride, max_scenes_per_record=max_scenes_per_record)
            if n <= 0:
                continue
            ranges.append(
                RecordingRange(
                    split=split,
                    city=city,
                    recording=rec,
                    start_idx=cursor,
                    end_idx=cursor + n,
                )
            )
            cursor += n
    return ranges


def _parse_pkl_idx(path: Path) -> Optional[int]:
    stem = path.stem  # sind_000000123
    if not stem.startswith("sind_"):
        return None
    try:
        return int(stem.split("_", 1)[1])
    except Exception:
        return None


def _load_preprocessed_files(preprocess_root: Path, splits: Sequence[str]) -> Dict[int, Path]:
    idx_to_path: Dict[int, Path] = {}
    for split in splits:
        split_dir = preprocess_root / split
        if not split_dir.exists():
            continue
        for p in sorted(split_dir.glob("sind_*.pkl")):
            idx = _parse_pkl_idx(p)
            if idx is not None:
                idx_to_path[idx] = p
    return idx_to_path


def _mirror_right_horizontal_lanes_to_left(
    road_points: np.ndarray,
    lane_labels: Optional[np.ndarray],
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Visualization-only map tweak.

    For Changchun, copy right-arm horizontal lanes and mirror them to the left side
    to enforce visual symmetry in rendered examples.
    """
    rp = np.asarray(road_points, dtype=np.float64)
    if rp.ndim != 3 or rp.shape[0] == 0 or rp.shape[-1] < 2:
        return road_points, lane_labels

    x_center = float(np.median(rp[:, :, 0]))
    right_src_idx: List[int] = []
    left_drop_idx: List[int] = []

    for i in range(rp.shape[0]):
        pts = rp[i, :, :2]
        finite = np.isfinite(pts).all(axis=1)
        pts = pts[finite]
        if pts.shape[0] < 2:
            continue
        p0 = pts[0]
        p1 = pts[-1]
        vec = p1 - p0
        is_horizontal = abs(float(vec[0])) > 1.2 * abs(float(vec[1]))
        if not is_horizontal:
            continue

        mean_x = float(np.mean(pts[:, 0]))
        min_x = float(np.min(pts[:, 0]))
        max_x = float(np.max(pts[:, 0]))
        on_right_arm = mean_x > (x_center + 2.0) and max_x > (x_center + 8.0)
        on_left_arm = mean_x < (x_center - 2.0) and min_x < (x_center - 8.0)

        if on_right_arm:
            right_src_idx.append(i)
        elif on_left_arm:
            left_drop_idx.append(i)

    if not right_src_idx:
        return road_points, lane_labels

    keep_mask = np.ones((rp.shape[0],), dtype=bool)
    if left_drop_idx:
        keep_mask[np.asarray(left_drop_idx, dtype=np.int64)] = False
    kept_rp = rp[keep_mask]

    right_lanes = rp[np.asarray(right_src_idx, dtype=np.int64)].copy()
    right_lanes[:, :, 0] = (2.0 * x_center) - right_lanes[:, :, 0]

    out_rp = np.concatenate([kept_rp, right_lanes], axis=0)

    if lane_labels is None:
        return out_rp, None

    ll = np.asarray(lane_labels)
    kept_ll = ll[keep_mask]
    mirrored_ll = ll[np.asarray(right_src_idx, dtype=np.int64)]
    out_ll = np.concatenate([kept_ll, mirrored_ll], axis=0)
    return out_rp, out_ll


def _render_pkl_to_png(
    pkl_path: Path,
    out_png: Path,
    adaptive_limits: bool,
    city: Optional[str] = None,
    changchun_mirror_lr: bool = False,
) -> None:
    with pkl_path.open("rb") as f:
        d = pickle.load(f)
    road_points = np.asarray(d.get("road_points"))
    lane_types = d.get("lane_types", None)
    agent_states = np.asarray(d.get("agent_states"))
    agent_types = d.get("agent_types", None)
    if road_points is None or road_points.size == 0:
        raise ValueError(f"road_points missing/empty in {pkl_path}")
    if agent_states is None or agent_states.size == 0:
        raise ValueError(f"agent_states missing/empty in {pkl_path}")

    agent_states_plot = _agent_states_for_plot(agent_states)
    agent_labels = _as_labels(agent_types)
    if agent_labels is None:
        agent_labels = np.zeros((agent_states_plot.shape[0],), dtype=np.int64)

    lane_labels = _as_labels(lane_types)

    road_points_plot = road_points
    lane_labels_plot = lane_labels
    if bool(changchun_mirror_lr) and city is not None and str(city).lower() == "changchun":
        road_points_plot, lane_labels_plot = _mirror_right_horizontal_lanes_to_left(
            road_points=road_points_plot,
            lane_labels=lane_labels_plot,
        )

    plot_scene(
        agent_states=agent_states_plot,
        road_points=road_points_plot,
        agent_types=agent_labels,
        lane_types=lane_labels_plot,
        name=out_png.name,
        save_dir=str(out_png.parent),
        return_fig=False,
        adaptive_limits=bool(adaptive_limits),
        route=None,
    )


def _make_video(frames_dir: Path, out_mp4: Path, fps: int, max_frame_side: int) -> None:
    frame_paths = sorted(frames_dir.glob("frame_*.png"))
    if not frame_paths:
        raise RuntimeError(f"No frames found in {frames_dir}")

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is not None:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-framerate",
            str(int(fps)),
            "-i",
            str(frames_dir / "frame_%03d.png"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(out_mp4),
        ]
        subprocess.run(cmd, check=True)
        return

    # Fallback: Python-side encoding (works when system ffmpeg binary is absent).
    try:
        import imageio.v2 as imageio  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "Could not create video: neither 'ffmpeg' binary nor Python 'imageio' is available. "
            f"Frames are still available in {frames_dir}"
        ) from exc

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    first = imageio.imread(frame_paths[0])
    if first.ndim < 2:
        raise RuntimeError(f"Unexpected frame shape for {frame_paths[0]}: {first.shape}")
    target_h, target_w = int(first.shape[0]), int(first.shape[1])

    if max_frame_side > 0:
        mx = max(target_h, target_w)
        if mx > max_frame_side:
            scale = float(max_frame_side) / float(mx)
            target_h = int(round(target_h * scale))
            target_w = int(round(target_w * scale))

    # x264 + yuv420p works best with even sizes.
    if target_w % 2 != 0:
        target_w -= 1
    if target_h % 2 != 0:
        target_h -= 1

    with imageio.get_writer(
        str(out_mp4),
        fps=int(fps),
        codec="mpeg4",
        pixelformat="yuv420p",
        macro_block_size=1,
    ) as writer:
        for frame_path in frame_paths:
            frame = imageio.imread(frame_path)
            if frame.ndim < 2:
                continue
            if frame.ndim == 3 and frame.shape[2] == 4:
                frame = frame[:, :, :3]
            if frame.dtype != np.uint8:
                frame = np.clip(frame, 0, 255).astype(np.uint8)
            h, w = int(frame.shape[0]), int(frame.shape[1])
            if (h, w) != (target_h, target_w):
                # Keep adaptive_limits visualization but normalize to a single video size.
                try:
                    from PIL import Image
                except Exception as exc:
                    raise RuntimeError(
                        "Frame sizes differ and Pillow is unavailable for resizing. "
                        f"First frame size is {(target_h, target_w)}, got {(h, w)} at {frame_path}"
                    ) from exc
                pil = Image.fromarray(frame)
                pil = pil.resize((target_w, target_h), Image.Resampling.BICUBIC)
                frame = np.asarray(pil)
            writer.append_data(frame)


def main() -> None:
    ap = argparse.ArgumentParser(description="Render per-city videos from existing preprocessed SiND cache.")
    ap.add_argument("--preprocess_root", type=str, required=True, help="Root with train/val/test sind_*.pkl files.")
    ap.add_argument("--raw_latest", type=str, default="/netscratch/akdogan/projects/scenario-dreamer/data/sind/raw_latest")
    ap.add_argument("--splits_dir", type=str, default="/netscratch/akdogan/projects/scenario-dreamer/data/sind/splits_sind")
    ap.add_argument("--splits", type=str, default="train,val,test")
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--max_scenes_per_record", type=int, default=300)
    ap.add_argument("--frames_per_city", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--max_frame_side", type=int, default=1920, help="Downscale frames so max(H,W) <= this before video encoding.")
    ap.add_argument(
        "--changchun_mirror_lr",
        action="store_true",
        help="Visualization-only: mirror right-arm horizontal lanes to left for Changchun scenes.",
    )
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--adaptive_limits", action="store_true")
    args = ap.parse_args()

    rng = random.Random(int(args.seed))
    preprocess_root = Path(args.preprocess_root)
    raw_latest = Path(args.raw_latest)
    splits_dir = Path(args.splits_dir)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    ranges = _build_ranges(
        raw_latest=raw_latest,
        splits_dir=splits_dir,
        splits=splits,
        stride=int(args.stride),
        max_scenes_per_record=int(args.max_scenes_per_record),
    )
    idx_to_path = _load_preprocessed_files(preprocess_root=preprocess_root, splits=splits)

    city_to_recordings: Dict[str, List[Tuple[RecordingRange, List[Path]]]] = {}
    for rr in ranges:
        paths: List[Path] = []
        for idx in range(rr.start_idx, rr.end_idx):
            p = idx_to_path.get(idx)
            if p is not None:
                paths.append(p)
        if not paths:
            continue
        city_to_recordings.setdefault(rr.city, []).append((rr, paths))

    summary = []
    for city, rec_entries in sorted(city_to_recordings.items()):
        # Prefer recordings long enough for requested sequence length.
        enough = [x for x in rec_entries if len(x[1]) >= int(args.frames_per_city)]
        candidates = enough if enough else rec_entries
        rr, rec_paths = rng.choice(candidates)

        n_take = min(int(args.frames_per_city), len(rec_paths))
        max_start = len(rec_paths) - n_take
        start = rng.randint(0, max_start) if max_start > 0 else 0
        selected = rec_paths[start : start + n_take]

        city_dir = out_root / city
        frames_dir = city_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)

        for i, pkl_path in enumerate(selected):
            out_png = frames_dir / f"frame_{i:03d}.png"
            _render_pkl_to_png(
                pkl_path=pkl_path,
                out_png=out_png,
                adaptive_limits=bool(args.adaptive_limits),
                city=city,
                changchun_mirror_lr=bool(args.changchun_mirror_lr),
            )

        out_mp4 = city_dir / f"{city}_random_seq.mp4"
        _make_video(
            frames_dir=frames_dir,
            out_mp4=out_mp4,
            fps=int(args.fps),
            max_frame_side=int(args.max_frame_side),
        )

        meta = {
            "city": city,
            "split": rr.split,
            "recording": rr.recording,
            "recording_start_idx": rr.start_idx,
            "recording_end_idx": rr.end_idx,
            "num_recording_frames_available": len(rec_paths),
            "num_frames_rendered": len(selected),
            "start_offset_within_recording": start,
            "first_pkl": str(selected[0]),
            "last_pkl": str(selected[-1]),
            "video_path": str(out_mp4),
        }
        (city_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        summary.append(meta)
        print(f"[OK] {city}: {out_mp4}")

    (out_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE] Wrote per-city videos to: {out_root}")


if __name__ == "__main__":
    main()
