#!/usr/bin/env python3
import argparse
import csv
import glob
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def pick_image(directory: str, prefix: str, sample_idx: int) -> str:
    patterns = [
        os.path.join(directory, f"{prefix}_epoch_*_batch_0_sample_{sample_idx}.png"),
        os.path.join(directory, f"{prefix}_sind_{sample_idx:09d}.png"),
    ]
    matches = []
    for pattern in patterns:
        matches = sorted(glob.glob(pattern))
        if matches:
            break
    if not matches:
        raise FileNotFoundError(f"No match for any of: {patterns}")
    return matches[-1]


def load_metrics(csv_path: str):
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    for row in reversed(rows):
        if row.get("loss"):
            return row
    raise RuntimeError(f"No metric row with loss found in {csv_path}")


def fmt(v: str) -> str:
    try:
        return f"{float(v):.4f}"
    except Exception:
        return str(v)


def metric_lines(label: str, row):
    keys = [
        ("loss", "loss"),
        ("agent_loss", "agent"),
        ("lane_loss", "lane"),
        ("lane_delta_loss", "delta"),
        ("lane_smoothness_loss", "smooth"),
        ("lane_length_loss", "length"),
        ("lane_anchor_loss", "anchor"),
        ("lane_endpoint_loss", "endpoint"),
        ("kl_loss", "kl"),
    ]
    lines = [label]
    for key, short in keys:
        if key in row and row[key] not in ("", None):
            lines.append(f"{short}: {fmt(row[key])}")
    return lines


def draw_text(draw, xy, text, font, fill=(20, 20, 20)):
    draw.text(xy, text, font=font, fill=fill)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det-dir", required=True)
    ap.add_argument("--stoch-dir", required=True)
    ap.add_argument("--stoch-mu-dir", required=True)
    ap.add_argument("--det-metrics", required=True)
    ap.add_argument("--stoch-metrics", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--num-samples", type=int, default=4)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    det_metrics = load_metrics(args.det_metrics)
    stoch_metrics = load_metrics(args.stoch_metrics)

    sample_images = []
    for i in range(args.num_samples):
        inp = Image.open(pick_image(args.stoch_dir, "input", i)).convert("RGB")
        det = Image.open(pick_image(args.det_dir, "recon", i)).convert("RGB")
        stoch = Image.open(pick_image(args.stoch_dir, "recon", i)).convert("RGB")
        stoch_mu = Image.open(pick_image(args.stoch_mu_dir, "recon", i)).convert("RGB")
        sample_images.append((inp, det, stoch, stoch_mu))

    font = ImageFont.load_default()
    title_h = 36
    pad = 16
    col_gap = 16
    row_gap = 24

    w, h = sample_images[0][0].size
    cols = 4
    board_w = pad * 2 + cols * w + (cols - 1) * col_gap
    board_h = pad * 2 + title_h + args.num_samples * h + (args.num_samples - 1) * row_gap
    board = Image.new("RGB", (board_w, board_h), (250, 250, 248))
    draw = ImageDraw.Draw(board)

    headers = ["Input", "Deterministic AE", "Stochastic AE (sampled)", "Stochastic AE (mu)"]
    for c, header in enumerate(headers):
        x = pad + c * (w + col_gap)
        draw_text(draw, (x, pad), header, font)

    y0 = pad + title_h
    for r, row_imgs in enumerate(sample_images):
        y = y0 + r * (h + row_gap)
        for c, img in enumerate(row_imgs):
            x = pad + c * (w + col_gap)
            board.paste(img, (x, y))
        draw_text(draw, (pad, y + 4), f"sample {r}", font, fill=(80, 80, 80))

    board_path = out_dir / "ae_comparison_board.png"
    board.save(board_path)

    card_w = 1100
    card_h = 520
    card = Image.new("RGB", (card_w, card_h), (252, 252, 250))
    draw = ImageDraw.Draw(card)
    draw_text(draw, (24, 20), "AE Comparison Metrics", font)
    draw_text(draw, (24, 44), "Deterministic baseline vs new stochastic run", font, fill=(80, 80, 80))

    x_left = 24
    x_right = 560
    y = 90
    for line in metric_lines("Deterministic baseline", det_metrics):
        draw_text(draw, (x_left, y), line, font)
        y += 22

    y = 90
    for line in metric_lines("Stochastic run", stoch_metrics):
        draw_text(draw, (x_right, y), line, font)
        y += 22

    notes = [
        "Images use the same Tianjin train samples for all columns.",
        "Deterministic AE = scenario_dreamer_autoencoder_sind_control_points_best_2639615",
        "Stochastic AE = scenario_dreamer_autoencoder_tianjin_7_28_1_full_control_points_stochastic_2657995",
        "Stochastic AE (mu) decodes posterior means from the same stochastic checkpoint.",
    ]
    y = 320
    for line in notes:
        draw_text(draw, (24, y), line, font, fill=(60, 60, 60))
        y += 22

    card_path = out_dir / "ae_comparison_metrics.png"
    card.save(card_path)

    print(board_path)
    print(card_path)


if __name__ == "__main__":
    main()
