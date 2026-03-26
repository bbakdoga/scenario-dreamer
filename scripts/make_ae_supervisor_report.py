#!/usr/bin/env python3
"""Generate simple supervisor-facing charts and an HTML report for AE runs.

This script avoids external plotting dependencies by writing SVG directly.
It creates:
  - dataset_split_sizes.svg
  - test_metrics.svg
  - index.html
"""

from __future__ import annotations

import argparse
import html
import os
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple


DEFAULT_METRICS = {
    "test_loss": 7.550727367401123,
    "test_agent_loss": 0.15079692006111145,
    "test_lane_loss": 0.5001904964447021,
    "test_lane_conn_loss": 0.16763269901275635,
    "test_kl_loss": 10.380602836608887,
    "test_agent_type_loss": 0.6178591847419739,
    "test_lane_type_loss": 3.323778582853265e-05,
}


def _count_split_files(dataset_dir: Path, split: str) -> int:
    split_dir = dataset_dir / split
    if not split_dir.is_dir():
        return 0
    return sum(1 for p in split_dir.iterdir() if p.is_file() and p.suffix == ".pkl")


def _svg_header(width: int, height: int) -> List[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#f5f5f3"/>',
    ]


def _svg_footer() -> List[str]:
    return ["</svg>"]


def _escape(text: str) -> str:
    return html.escape(str(text), quote=True)


def _write_svg(path: Path, lines: Sequence[str]) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _make_bar_chart(
    title: str,
    items: Sequence[Tuple[str, float]],
    out_path: Path,
    width: int = 900,
    height: int = 520,
    bar_color: str = "#4f81bd",
    value_fmt: str = "{:.2f}",
) -> None:
    left = 110
    right = 40
    top = 85
    bottom = 90
    chart_w = width - left - right
    chart_h = height - top - bottom
    max_value = max((value for _, value in items), default=1.0)
    if max_value <= 0:
        max_value = 1.0

    n = max(len(items), 1)
    gap = 18
    bar_w = max(28, (chart_w - gap * (n - 1)) / n)

    lines = _svg_header(width, height)
    lines.append(
        f'<text x="{width/2:.1f}" y="42" text-anchor="middle" '
        'font-family="Arial, sans-serif" font-size="26" font-weight="700" fill="#222">'
        f"{_escape(title)}</text>"
    )
    lines.append(
        f'<line x1="{left}" y1="{top + chart_h}" x2="{left + chart_w}" y2="{top + chart_h}" '
        'stroke="#444" stroke-width="2"/>'
    )
    lines.append(
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + chart_h}" '
        'stroke="#444" stroke-width="2"/>'
    )

    for idx in range(6):
        frac = idx / 5
        y = top + chart_h - frac * chart_h
        tick_value = frac * max_value
        lines.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{left + chart_w}" y2="{y:.1f}" '
            'stroke="#d7d7d7" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{left - 12}" y="{y + 5:.1f}" text-anchor="end" '
            'font-family="Arial, sans-serif" font-size="13" fill="#444">'
            f"{_escape(value_fmt.format(tick_value))}</text>"
        )

    for i, (label, value) in enumerate(items):
        x = left + i * (bar_w + gap)
        bar_h = 0 if value <= 0 else (value / max_value) * chart_h
        y = top + chart_h - bar_h
        lines.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" '
            f'fill="{bar_color}" rx="6" ry="6"/>'
        )
        lines.append(
            f'<text x="{x + bar_w / 2:.1f}" y="{y - 8:.1f}" text-anchor="middle" '
            'font-family="Arial, sans-serif" font-size="13" font-weight="700" fill="#1f1f1f">'
            f"{_escape(value_fmt.format(value))}</text>"
        )
        lines.append(
            f'<text x="{x + bar_w / 2:.1f}" y="{top + chart_h + 24}" text-anchor="middle" '
            'font-family="Arial, sans-serif" font-size="12" fill="#333">'
            f"{_escape(label)}</text>"
        )

    lines.extend(_svg_footer())
    _write_svg(out_path, lines)


def _draw_bar_group(
    lines: List[str],
    x: int,
    y: int,
    width: int,
    height: int,
    title: str,
    items: Sequence[Tuple[str, float]],
    bar_color: str,
    value_fmt: str,
) -> None:
    lines.append(
        f'<text x="{x + width/2:.1f}" y="{y + 28}" text-anchor="middle" '
        'font-family="Arial, sans-serif" font-size="24" font-weight="700" fill="#222">'
        f"{_escape(title)}</text>"
    )
    chart_left = x + 55
    chart_top = y + 60
    chart_w = width - 75
    chart_h = height - 110
    max_value = max((value for _, value in items), default=1.0)
    if max_value <= 0:
        max_value = 1.0

    lines.append(
        f'<line x1="{chart_left}" y1="{chart_top + chart_h}" x2="{chart_left + chart_w}" y2="{chart_top + chart_h}" '
        'stroke="#444" stroke-width="2"/>'
    )
    lines.append(
        f'<line x1="{chart_left}" y1="{chart_top}" x2="{chart_left}" y2="{chart_top + chart_h}" '
        'stroke="#444" stroke-width="2"/>'
    )

    for idx in range(5):
        frac = idx / 4
        gy = chart_top + chart_h - frac * chart_h
        gv = frac * max_value
        lines.append(
            f'<line x1="{chart_left}" y1="{gy:.1f}" x2="{chart_left + chart_w}" y2="{gy:.1f}" '
            'stroke="#dedede" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{chart_left - 10}" y="{gy + 4:.1f}" text-anchor="end" '
            'font-family="Arial, sans-serif" font-size="12" fill="#444">'
            f"{_escape(value_fmt.format(gv))}</text>"
        )

    gap = 16
    n = max(len(items), 1)
    bar_w = max(26.0, (chart_w - gap * (n - 1)) / n)
    for i, (label, value) in enumerate(items):
        bx = chart_left + i * (bar_w + gap)
        bh = 0 if value <= 0 else (value / max_value) * chart_h
        by = chart_top + chart_h - bh
        lines.append(
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" '
            f'fill="{bar_color}" rx="6" ry="6"/>'
        )
        lines.append(
            f'<text x="{bx + bar_w/2:.1f}" y="{by - 7:.1f}" text-anchor="middle" '
            'font-family="Arial, sans-serif" font-size="11" font-weight="700" fill="#222">'
            f"{_escape(value_fmt.format(value))}</text>"
        )
        lines.append(
            f'<text x="{bx + bar_w/2:.1f}" y="{chart_top + chart_h + 20}" text-anchor="middle" '
            'font-family="Arial, sans-serif" font-size="11" fill="#333">'
            f"{_escape(label)}</text>"
        )


def _make_overview_svg(
    out_path: Path,
    dataset_dir: Path,
    eval_dir: Path,
    run_name: str,
    split_counts: Sequence[Tuple[str, int]],
    metric_items: Sequence[Tuple[str, float]],
) -> None:
    width = 1500
    height = 900
    lines = _svg_header(width, height)
    lines.append('<rect x="22" y="22" width="1456" height="856" rx="16" ry="16" fill="#ffffff" stroke="#d8d8d8"/>')
    lines.append(
        '<text x="60" y="78" font-family="Arial, sans-serif" font-size="34" '
        'font-weight="700" fill="#1e1e1e">Scenario Dreamer Autoencoder Summary</text>'
    )
    lines.append(
        f'<text x="60" y="116" font-family="Arial, sans-serif" font-size="18" fill="#4b4b4b">'
        f'{_escape("Run: " + run_name)}</text>'
    )
    lines.append(
        f'<text x="60" y="145" font-family="Arial, sans-serif" font-size="16" fill="#5a5a5a">'
        f'{_escape("Dataset cache: " + str(dataset_dir))}</text>'
    )
    lines.append(
        f'<text x="60" y="171" font-family="Arial, sans-serif" font-size="16" fill="#5a5a5a">'
        f'{_escape("Eval images: " + str(eval_dir))}</text>'
    )

    lines.append('<rect x="50" y="210" width="620" height="310" rx="12" ry="12" fill="#fafaf8" stroke="#e1e1df"/>')
    _draw_bar_group(
        lines,
        x=50,
        y=210,
        width=620,
        height=310,
        title="Filtered SiND Split Sizes",
        items=[(name, float(count)) for name, count in split_counts],
        bar_color="#5b8c5a",
        value_fmt="{:.0f}",
    )

    lines.append('<rect x="705" y="210" width="745" height="310" rx="12" ry="12" fill="#fafaf8" stroke="#e1e1df"/>')
    _draw_bar_group(
        lines,
        x=705,
        y=210,
        width=745,
        height=310,
        title="Current Test Metrics",
        items=[(name.replace("test_", ""), value) for name, value in metric_items],
        bar_color="#c26d3a",
        value_fmt="{:.3f}",
    )

    lines.append('<rect x="50" y="555" width="1400" height="285" rx="12" ry="12" fill="#fafaf8" stroke="#e1e1df"/>')
    lines.append(
        '<text x="75" y="592" font-family="Arial, sans-serif" font-size="24" font-weight="700" fill="#222">'
        'Supervisor Notes</text>'
    )
    notes = [
        "The filtered cache contains 9,900 train / 2,400 val / 300 test scenarios.",
        "This checkpoint was evaluated on the filtered test split using matched input/reconstruction pairs.",
        "The lane reconstruction quality is currently weak on difficult scenes, especially dense intersections.",
        "The current run used 2,000 max steps, which is likely too short for stable convergence.",
        "Recommendation: continue training with a substantially higher max_steps budget before final comparison.",
    ]
    for i, note in enumerate(notes):
        lines.append(
            f'<text x="85" y="{628 + i * 38}" font-family="Arial, sans-serif" font-size="19" fill="#2f2f2f">'
            f'{_escape(str(i + 1) + ". " + note)}</text>'
        )

    lines.extend(_svg_footer())
    _write_svg(out_path, lines)


def _make_reconstruction_sheet_svg(
    out_path: Path,
    eval_dir: Path,
    sample_limit: int,
) -> None:
    stems = _pair_stems(eval_dir)[:sample_limit]
    rows = max(len(stems), 1)
    row_h = 260
    width = 1500
    height = 120 + rows * row_h
    lines = _svg_header(width, height)
    lines.append(
        '<text x="60" y="62" font-family="Arial, sans-serif" font-size="32" '
        'font-weight="700" fill="#1e1e1e">Matched Reconstruction Examples</text>'
    )
    lines.append(
        '<text x="60" y="92" font-family="Arial, sans-serif" font-size="16" fill="#555">'
        'Each row shows the exact input cache sample and its corresponding autoencoder reconstruction.</text>'
    )
    if not stems:
        lines.append(
            '<text x="60" y="150" font-family="Arial, sans-serif" font-size="18" fill="#333">'
            'No matched input/reconstruction pairs found.</text>'
        )
        lines.extend(_svg_footer())
        _write_svg(out_path, lines)
        return

    x_input = 60
    x_recon = 780
    img_w = 620
    img_h = 220

    for i, stem in enumerate(stems):
        y = 120 + i * row_h
        input_name = f"input_{stem}"
        recon_name = f"recon_{stem}"
        input_rel = os.path.relpath(eval_dir / input_name, out_path.parent)
        recon_rel = os.path.relpath(eval_dir / recon_name, out_path.parent)
        lines.append(
            f'<text x="60" y="{y + 20}" font-family="Arial, sans-serif" font-size="18" '
            f'font-weight="700" fill="#222">{_escape(stem)}</text>'
        )
        lines.append(
            f'<text x="{x_input}" y="{y + 44}" font-family="Arial, sans-serif" font-size="14" fill="#444">Input</text>'
        )
        lines.append(
            f'<text x="{x_recon}" y="{y + 44}" font-family="Arial, sans-serif" font-size="14" fill="#444">Reconstruction</text>'
        )
        lines.append(
            f'<rect x="{x_input}" y="{y + 54}" width="{img_w}" height="{img_h}" fill="#fff" stroke="#cfcfcf"/>'
        )
        lines.append(
            f'<rect x="{x_recon}" y="{y + 54}" width="{img_w}" height="{img_h}" fill="#fff" stroke="#cfcfcf"/>'
        )
        lines.append(
            f'<image href="{_escape(input_rel)}" x="{x_input}" y="{y + 54}" width="{img_w}" height="{img_h}" preserveAspectRatio="xMidYMid meet"/>'
        )
        lines.append(
            f'<image href="{_escape(recon_rel)}" x="{x_recon}" y="{y + 54}" width="{img_w}" height="{img_h}" preserveAspectRatio="xMidYMid meet"/>'
        )

    lines.extend(_svg_footer())
    _write_svg(out_path, lines)


def _pair_stems(eval_dir: Path) -> List[str]:
    inputs = {}
    recons = {}
    for path in eval_dir.iterdir():
        if not path.is_file() or path.suffix.lower() != ".png":
            continue
        name = path.name
        if name.startswith("input_"):
            inputs[name[len("input_") :]] = path
        elif name.startswith("recon_"):
            recons[name[len("recon_") :]] = path
    stems = sorted(set(inputs).intersection(recons))
    return stems


def _build_report_html(
    dataset_dir: Path,
    eval_dir: Path,
    out_dir: Path,
    run_name: str,
    split_counts: Sequence[Tuple[str, int]],
    metric_items: Sequence[Tuple[str, float]],
    sample_limit: int,
) -> str:
    stems = _pair_stems(eval_dir)[:sample_limit]
    rel_dataset_svg = "dataset_split_sizes.svg"
    rel_metrics_svg = "test_metrics.svg"
    sections: List[str] = []

    sections.append(
        "<section><h2>Run Summary</h2>"
        f"<p><strong>Run:</strong> {html.escape(run_name)}</p>"
        f"<p><strong>Dataset cache:</strong> {html.escape(str(dataset_dir))}</p>"
        f"<p><strong>Eval images:</strong> {html.escape(str(eval_dir))}</p>"
        "</section>"
    )

    sections.append(
        "<section><h2>Charts</h2>"
        f'<img src="{rel_dataset_svg}" alt="Dataset split sizes" class="chart"/>'
        f'<img src="{rel_metrics_svg}" alt="Test metrics" class="chart"/>'
        "</section>"
    )

    sections.append("<section><h2>Key Numbers</h2><table><thead><tr><th>Metric</th><th>Value</th></tr></thead><tbody>")
    for name, value in metric_items:
        sections.append(
            f"<tr><td>{html.escape(name)}</td><td>{value:.6f}</td></tr>"
        )
    sections.append("</tbody></table></section>")

    sections.append("<section><h2>Reconstruction Examples</h2>")
    if not stems:
        sections.append("<p>No matched input/recon image pairs found.</p>")
    else:
        for stem in stems:
            input_name = f"input_{stem}"
            recon_name = f"recon_{stem}"
            input_rel = os.path.relpath(eval_dir / input_name, out_dir)
            recon_rel = os.path.relpath(eval_dir / recon_name, out_dir)
            sections.append(
                '<div class="pair">'
                f"<h3>{html.escape(stem)}</h3>"
                '<div class="images">'
                f'<figure><figcaption>Input</figcaption><img src="{html.escape(input_rel)}" alt="Input {html.escape(stem)}"/></figure>'
                f'<figure><figcaption>Reconstruction</figcaption><img src="{html.escape(recon_rel)}" alt="Reconstruction {html.escape(stem)}"/></figure>'
                "</div>"
                "</div>"
            )
    sections.append("</section>")

    split_summary = ", ".join(f"{name}: {count}" for name, count in split_counts)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Scenario Dreamer AE Report</title>
  <style>
    body {{
      font-family: Arial, sans-serif;
      background: #fafaf8;
      color: #1d1d1d;
      margin: 24px;
      line-height: 1.45;
    }}
    h1, h2, h3 {{
      margin-bottom: 8px;
    }}
    section {{
      margin-bottom: 28px;
      padding: 18px;
      background: white;
      border: 1px solid #ddd;
      border-radius: 10px;
    }}
    .chart {{
      display: block;
      width: min(900px, 100%);
      margin-bottom: 18px;
      border: 1px solid #ddd;
      border-radius: 8px;
      background: #fff;
    }}
    table {{
      border-collapse: collapse;
      min-width: 420px;
    }}
    th, td {{
      border: 1px solid #d9d9d9;
      padding: 8px 10px;
      text-align: left;
    }}
    th {{
      background: #efefef;
    }}
    .pair {{
      margin-bottom: 24px;
    }}
    .images {{
      display: flex;
      gap: 16px;
      flex-wrap: wrap;
    }}
    figure {{
      margin: 0;
    }}
    figcaption {{
      font-weight: 700;
      margin-bottom: 6px;
    }}
    img {{
      max-width: 480px;
      width: 100%;
      height: auto;
      border: 1px solid #ccc;
      border-radius: 6px;
      background: #f5f5f5;
    }}
    .subtle {{
      color: #555;
    }}
  </style>
</head>
<body>
  <h1>Scenario Dreamer Autoencoder Report</h1>
  <p class="subtle">Dataset split counts: {html.escape(split_summary)}</p>
  {''.join(sections)}
</body>
</html>
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate simple AE charts and an HTML report.")
    parser.add_argument("--dataset-dir", required=True, help="Preprocessed dataset root containing train/val/test.")
    parser.add_argument("--eval-dir", required=True, help="Directory containing input_*.png and recon_*.png files.")
    parser.add_argument("--out-dir", required=True, help="Output directory for SVG charts and HTML report.")
    parser.add_argument("--run-name", required=True, help="Run name shown in the report.")
    parser.add_argument(
        "--sample-limit",
        type=int,
        default=6,
        help="How many input/reconstruction pairs to include in the HTML report.",
    )
    parser.add_argument(
        "--metric",
        action="append",
        default=[],
        help="Override/add metric as name=value. Can be passed multiple times.",
    )
    return parser.parse_args()


def _parse_metrics(metric_args: Iterable[str]) -> List[Tuple[str, float]]:
    metrics = dict(DEFAULT_METRICS)
    for item in metric_args:
        if "=" not in item:
            raise ValueError(f"Invalid --metric '{item}'. Expected name=value.")
        name, raw_value = item.split("=", 1)
        metrics[name.strip()] = float(raw_value)
    preferred_order = [
        "test_loss",
        "test_agent_loss",
        "test_lane_loss",
        "test_lane_conn_loss",
        "test_kl_loss",
        "test_agent_type_loss",
        "test_lane_type_loss",
    ]
    ordered = [(name, metrics[name]) for name in preferred_order if name in metrics]
    for name in sorted(metrics):
        if name not in {n for n, _ in ordered}:
            ordered.append((name, metrics[name]))
    return ordered


def main() -> None:
    args = parse_args()
    dataset_dir = Path(args.dataset_dir).resolve()
    eval_dir = Path(args.eval_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    split_counts = [
        ("train", _count_split_files(dataset_dir, "train")),
        ("val", _count_split_files(dataset_dir, "val")),
        ("test", _count_split_files(dataset_dir, "test")),
    ]
    metric_items = _parse_metrics(args.metric)

    _make_bar_chart(
        title="Filtered SiND Dataset Split Sizes",
        items=[(name, float(count)) for name, count in split_counts],
        out_path=out_dir / "dataset_split_sizes.svg",
        bar_color="#5b8c5a",
        value_fmt="{:.0f}",
    )
    _make_bar_chart(
        title="Autoencoder Test Metrics",
        items=[(name.replace("test_", ""), value) for name, value in metric_items],
        out_path=out_dir / "test_metrics.svg",
        bar_color="#c26d3a",
        value_fmt="{:.3f}",
    )
    _make_overview_svg(
        out_path=out_dir / "overview_summary.svg",
        dataset_dir=dataset_dir,
        eval_dir=eval_dir,
        run_name=args.run_name,
        split_counts=split_counts,
        metric_items=metric_items,
    )
    _make_reconstruction_sheet_svg(
        out_path=out_dir / "reconstruction_examples.svg",
        eval_dir=eval_dir,
        sample_limit=args.sample_limit,
    )

    report_html = _build_report_html(
        dataset_dir=dataset_dir,
        eval_dir=eval_dir,
        out_dir=out_dir,
        run_name=args.run_name,
        split_counts=split_counts,
        metric_items=metric_items,
        sample_limit=args.sample_limit,
    )
    (out_dir / "index.html").write_text(report_html, encoding="utf-8")

    print(f"Report written to: {out_dir}")
    print(f"Open: {out_dir / 'index.html'}")


if __name__ == "__main__":
    main()
