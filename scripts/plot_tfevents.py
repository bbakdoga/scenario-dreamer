#!/usr/bin/env python3

import argparse
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


def _try_import_matplotlib():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # noqa: F401

        return plt
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "matplotlib is required to generate charts. Install it (e.g. `pip install matplotlib`)."
        ) from e


def _try_import_event_accumulator():
    try:
        from tensorboard.backend.event_processing import event_accumulator

        return event_accumulator
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "tensorboard is required to read tfevents. Install it (e.g. `pip install tensorboard`)."
        ) from e


def _find_event_files(root: Path) -> List[Path]:
    if root.is_file() and root.name.startswith("events.out.tfevents"):
        return [root]
    if not root.exists():
        raise FileNotFoundError(root)
    files = sorted(root.rglob("events.out.tfevents*"))
    return files


def _sanitize_filename(s: str) -> str:
    # keep it readable but filesystem-safe
    s = s.strip().replace(" ", "_")
    s = re.sub(r"[^a-zA-Z0-9_\-./]+", "_", s)
    s = s.replace("/", "__")
    return s[:200]


def _read_scalars(event_file: Path, size_guidance: int = 200000):
    event_accumulator = _try_import_event_accumulator()
    ea = event_accumulator.EventAccumulator(
        str(event_file),
        size_guidance={
            event_accumulator.SCALARS: size_guidance,
        },
    )
    ea.Reload()
    tags = ea.Tags().get("scalars", [])
    scalars: Dict[str, List[Tuple[int, float]]] = {}
    for tag in tags:
        events = ea.Scalars(tag)
        scalars[tag] = [(e.step, float(e.value)) for e in events]
    return scalars


def _select_tags(tags: Sequence[str], include: Optional[str], exclude: Optional[str]) -> List[str]:
    out = list(tags)
    if include:
        inc = re.compile(include)
        out = [t for t in out if inc.search(t)]
    if exclude:
        exc = re.compile(exclude)
        out = [t for t in out if not exc.search(t)]
    return sorted(out)


def plot_event_file(
    event_file: Path,
    out_dir: Path,
    include: Optional[str],
    exclude: Optional[str],
    max_points: int,
) -> List[Path]:
    plt = _try_import_matplotlib()

    scalars = _read_scalars(event_file)
    tags = _select_tags(list(scalars.keys()), include=include, exclude=exclude)
    if not tags:
        raise ValueError(f"No scalar tags matched include/exclude in {event_file}")

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []

    for tag in tags:
        points = scalars[tag]
        if not points:
            continue
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]

        if max_points > 0 and len(xs) > max_points:
            stride = max(1, len(xs) // max_points)
            xs = xs[::stride]
            ys = ys[::stride]

        fig = plt.figure(figsize=(10, 4), dpi=160)
        ax = fig.add_subplot(1, 1, 1)
        ax.plot(xs, ys, linewidth=1.2)
        ax.set_title(f"{event_file.parent.name}: {tag}")
        ax.set_xlabel("step")
        ax.set_ylabel(tag)
        ax.grid(True, alpha=0.3)

        out_path = out_dir / f"{event_file.parent.name}__{_sanitize_filename(tag)}.png"
        fig.tight_layout()
        fig.savefig(out_path)
        plt.close(fig)
        saved.append(out_path)

    return saved


def main():
    p = argparse.ArgumentParser(description="Plot TensorBoard tfevents scalars into PNG charts")
    p.add_argument("--run-dir", type=str, required=True, help="Directory (or a specific tfevents file) to search")
    p.add_argument("--out-dir", type=str, required=True, help="Output directory for plots")
    p.add_argument("--include", type=str, default=None, help="Regex of scalar tags to include (e.g. 'loss|lr')")
    p.add_argument("--exclude", type=str, default=None, help="Regex of scalar tags to exclude")
    p.add_argument("--max-points", type=int, default=5000, help="Downsample to at most this many points per plot")
    args = p.parse_args()

    root = Path(args.run_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()

    event_files = _find_event_files(root)
    if not event_files:
        raise FileNotFoundError(f"No events.out.tfevents* found under: {root}")

    # Prefer the latest-modified event file if multiple exist.
    event_files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    event_file = event_files[0]

    saved = plot_event_file(
        event_file,
        out_dir=out_dir,
        include=args.include,
        exclude=args.exclude,
        max_points=args.max_points,
    )

    print(f"Using event file: {event_file}")
    print(f"Saved {len(saved)} plot(s) to: {out_dir}")


if __name__ == "__main__":
    main()
