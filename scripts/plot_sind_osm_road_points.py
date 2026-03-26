#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, List

import numpy as np

from data_processing.sind.io_utils import parse_lanelet_osm


def _pick_osm_files(raw_latest: Path, cities_arg: str | None) -> List[Path]:
    if cities_arg:
        cities = [c.strip() for c in cities_arg.split(",") if c.strip()]
    else:
        cities = sorted([p.name for p in raw_latest.iterdir() if p.is_dir()])

    osm_files: List[Path] = []
    for city in cities:
        city_dir = raw_latest / city
        if not city_dir.exists():
            print(f"[WARN] Missing city dir: {city_dir}")
            continue
        matches = sorted(city_dir.glob("*.osm"))
        if not matches:
            print(f"[WARN] No OSM file found in: {city_dir}")
            continue
        osm_files.append(matches[0])
    return osm_files


def _iter_valid_polylines(road_points: np.ndarray) -> Iterable[np.ndarray]:
    rp = np.asarray(road_points, dtype=np.float64)
    if rp.ndim != 3 or rp.shape[-1] < 2:
        return []

    polylines: List[np.ndarray] = []
    for lane in rp[:, :, :2]:
        finite = np.isfinite(lane).all(axis=1)
        lane = lane[finite]
        if lane.shape[0] < 2:
            continue
        polylines.append(lane)
    return polylines


def _plot_one(osm_path: Path, out_png: Path, max_lanes: int, include_tl: bool) -> None:
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "Missing dependency 'matplotlib'. Run this in your ScenarioDreamer container/environment."
        ) from exc

    road_points, _, tl_polys_by_id = parse_lanelet_osm(osm_path, max_lanes=max_lanes)

    fig, ax = plt.subplots(figsize=(10, 10))

    lane_count = 0
    for lane in _iter_valid_polylines(road_points):
        ax.plot(
            lane[:, 0],
            lane[:, 1],
            color="#6f6f6f",
            linewidth=1.2,
            linestyle=(0, (6, 4)),
            zorder=2,
        )
        lane_count += 1

    tl_count = 0
    if include_tl and tl_polys_by_id:
        for poly in tl_polys_by_id.values():
            poly = np.asarray(poly, dtype=np.float64)
            finite = np.isfinite(poly).all(axis=1)
            poly = poly[finite]
            if poly.shape[0] < 2:
                continue
            ax.plot(
                poly[:, 0],
                poly[:, 1],
                color="red",
                linewidth=1.2,
                linestyle=(0, (6, 4)),
                zorder=3,
            )
            tl_count += 1

    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    ax.set_title(f"{osm_path.parent.name}: road_points={lane_count}, tl={tl_count}")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"[OK] wrote {out_png}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot raw road_points returned by parse_lanelet_osm().")
    ap.add_argument(
        "--raw_latest",
        type=str,
        default="/netscratch/akdogan/projects/scenario-dreamer/data/sind/raw_latest",
        help="Root containing per-city SiND folders and .osm maps.",
    )
    ap.add_argument(
        "--cities",
        type=str,
        default=None,
        help="Comma-separated city names. Default: all city dirs under raw_latest.",
    )
    ap.add_argument(
        "--max_lanes",
        type=int,
        default=256,
        help="Maximum number of lane centerlines to parse from each OSM.",
    )
    ap.add_argument(
        "--include_tl",
        action="store_true",
        help="Also overlay traffic-light polylines returned by parse_lanelet_osm().",
    )
    ap.add_argument(
        "--out_dir",
        type=str,
        default="/netscratch/akdogan/projects/scenario-dreamer/outputs/viz/viz_sind_osm_road_points",
        help="Directory where PNGs will be written.",
    )
    args = ap.parse_args()

    raw_latest = Path(args.raw_latest)
    out_dir = Path(args.out_dir)

    osm_files = _pick_osm_files(raw_latest=raw_latest, cities_arg=args.cities)
    if not osm_files:
        raise SystemExit("No OSM files found to plot.")

    for osm_path in osm_files:
        city = osm_path.parent.name
        out_png = out_dir / f"{city}_road_points.png"
        _plot_one(
            osm_path=osm_path,
            out_png=out_png,
            max_lanes=int(args.max_lanes),
            include_tl=bool(args.include_tl),
        )


if __name__ == "__main__":
    main()
