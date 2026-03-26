#!/usr/bin/env python3

import argparse
import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


def _try_import_matplotlib():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # noqa: F401

        return plt
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "matplotlib is required to generate charts. "
            "Install it in your environment (e.g. `pip install matplotlib`)."
        ) from e


def _is_number(x: str) -> bool:
    try:
        float(x)
        return True
    except Exception:
        return False


def _read_metrics_csv(path: Path) -> Dict[str, List[Optional[float]]]:
    with path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"No header found in metrics file: {path}")

        cols: Dict[str, List[Optional[float]]] = {k: [] for k in reader.fieldnames}
        for row in reader:
            for k in cols.keys():
                v = row.get(k, "")
                if v is None or v == "":
                    cols[k].append(None)
                elif _is_number(v):
                    cols[k].append(float(v))
                else:
                    cols[k].append(None)
    return cols


def _pick_x_axis(cols: Dict[str, List[Optional[float]]], preferred: str) -> str:
    if preferred in cols:
        return preferred
    for candidate in ("step", "global_step", "epoch"):
        if candidate in cols:
            return candidate
    # fallback to row index (generated later)
    return "_index"


def _ema(values: Sequence[Optional[float]], alpha: float) -> List[Optional[float]]:
    out: List[Optional[float]] = []
    m: Optional[float] = None
    for v in values:
        if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
            out.append(m)
            continue
        if m is None:
            m = float(v)
        else:
            m = alpha * float(v) + (1 - alpha) * m
        out.append(m)
    return out


def _downsample_xy(x: Sequence[float], y: Sequence[Optional[float]], max_points: int) -> Tuple[List[float], List[Optional[float]]]:
    if max_points <= 0 or len(x) <= max_points:
        return list(x), list(y)
    stride = max(1, len(x) // max_points)
    xs: List[float] = []
    ys: List[Optional[float]] = []
    for i in range(0, len(x), stride):
        xs.append(float(x[i]))
        ys.append(y[i])
    return xs, ys


def _sanitize_filename(s: str) -> str:
    # Keep readable but filesystem-safe; avoid creating subdirectories.
    s = s.strip().replace(" ", "_")
    s = s.replace("/", "__")
    s = re.sub(r"[^a-zA-Z0-9_\-\.]+", "_", s)
    return s[:200]


def _select_y_columns(
    cols: Dict[str, List[Optional[float]]],
    include: Optional[str],
    exclude: Optional[str],
    x_col: str,
) -> List[str]:
    candidates = [k for k in cols.keys() if k not in {x_col, "epoch", "step", "global_step"}]

    if include:
        inc_re = re.compile(include)
        candidates = [k for k in candidates if inc_re.search(k)]
    if exclude:
        exc_re = re.compile(exclude)
        candidates = [k for k in candidates if not exc_re.search(k)]

    # Keep only columns that have at least one numeric entry
    out: List[str] = []
    for k in candidates:
        if any(v is not None for v in cols[k]):
            out.append(k)
    return sorted(out)


def _resolve_metrics_files(run_dir: Optional[Path], metrics_path: Optional[Path]) -> List[Path]:
    if metrics_path is not None:
        if metrics_path.is_file():
            return [metrics_path]
        raise FileNotFoundError(f"metrics.csv not found: {metrics_path}")

    if run_dir is None:
        raise ValueError("Provide either --run-dir or --metrics")

    run_dir = run_dir.expanduser().resolve()
    if not run_dir.exists():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    # Common layouts: <run>/metrics.csv, <run>/lightning_logs/**/metrics.csv, <run>/**/metrics.csv
    direct = run_dir / "metrics.csv"
    if direct.is_file():
        return [direct]

    found = sorted(run_dir.rglob("metrics.csv"))
    if not found:
        raise FileNotFoundError(f"No metrics.csv found under: {run_dir}")

    # If multiple are present, prefer the deepest paths (often lightning_logs/version_x/metrics.csv)
    found.sort(key=lambda p: len(p.parts), reverse=True)
    return found[:10]


def plot_one(
    metrics_csv: Path,
    out_dir: Path,
    x: str,
    include: Optional[str],
    exclude: Optional[str],
    ema_alpha: Optional[float],
    max_points: int,
) -> List[Path]:
    plt = _try_import_matplotlib()

    cols = _read_metrics_csv(metrics_csv)
    x_col = _pick_x_axis(cols, x)

    if x_col == "_index":
        x_values = list(range(len(next(iter(cols.values()), []))))
    else:
        raw = cols.get(x_col, [])
        x_values = [float(i) if v is None else float(v) for i, v in enumerate(raw)]

    y_cols = _select_y_columns(cols, include=include, exclude=exclude, x_col=x_col)
    if not y_cols:
        raise ValueError(
            f"No numeric columns to plot in {metrics_csv}. "
            f"Try --include 'loss|lr' or inspect the header."
        )

    out_dir.mkdir(parents=True, exist_ok=True)

    saved: List[Path] = []
    stem = metrics_csv.parent.name
    for y_col in y_cols:
        y_values = cols[y_col]
        if ema_alpha is not None:
            y_values = _ema(y_values, alpha=ema_alpha)

        xs, ys = _downsample_xy(x_values, y_values, max_points=max_points)

        fig = plt.figure(figsize=(10, 4), dpi=160)
        ax = fig.add_subplot(1, 1, 1)
        ax.plot(xs, ys, linewidth=1.2)
        ax.set_title(f"{stem}: {y_col}")
        ax.set_xlabel(x_col)
        ax.set_ylabel(y_col)
        ax.grid(True, alpha=0.3)

        out_path = out_dir / f"{stem}__{_sanitize_filename(y_col)}.png"
        fig.tight_layout()
        fig.savefig(out_path)
        plt.close(fig)
        saved.append(out_path)

    return saved


def main():
    p = argparse.ArgumentParser(description="Plot ScenarioDreamer Lightning CSVLogger metrics.csv into PNG charts")
    p.add_argument("--run-dir", type=str, default=None, help="Run directory to search for metrics.csv")
    p.add_argument("--metrics", type=str, default=None, help="Explicit path to a metrics.csv")
    p.add_argument("--out-dir", type=str, default=None, help="Output directory for plots (default: <run>/plots)")
    p.add_argument("--x", type=str, default="step", help="X axis column (default: step; falls back to epoch)")
    p.add_argument("--include", type=str, default=None, help="Regex of metric columns to include (e.g. 'loss|lr')")
    p.add_argument("--exclude", type=str, default="^val/|^test/|^train/|^hp_|wall_time|time", help="Regex of metric columns to exclude")
    p.add_argument("--ema", type=float, default=None, help="EMA smoothing alpha (e.g. 0.1). Disabled by default")
    p.add_argument("--max-points", type=int, default=5000, help="Downsample to at most this many points per plot")
    args = p.parse_args()

    run_dir = Path(args.run_dir).expanduser() if args.run_dir else None
    metrics_path = Path(args.metrics).expanduser() if args.metrics else None

    metrics_files = _resolve_metrics_files(run_dir, metrics_path)

    if args.out_dir:
        out_dir = Path(args.out_dir).expanduser().resolve()
    else:
        # If run-dir unspecified but metrics is provided, use metrics parent.
        base = run_dir.resolve() if run_dir else metrics_files[0].parent
        out_dir = base / "plots"

    all_saved: List[Path] = []
    for mf in metrics_files:
        all_saved.extend(
            plot_one(
                mf,
                out_dir=out_dir,
                x=args.x,
                include=args.include,
                exclude=args.exclude,
                ema_alpha=args.ema,
                max_points=args.max_points,
            )
        )

    print(f"Saved {len(all_saved)} plot(s) to: {out_dir}")


if __name__ == "__main__":
    main()
