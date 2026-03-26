#!/usr/bin/env python3
import argparse
import glob
import json
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def pick_image(directory: str, prefix: str, sample_idx: int) -> str:
    patterns = [
        os.path.join(directory, f"{prefix}_sample_{sample_idx}.png"),
        os.path.join(directory, f"{prefix}_sind_{sample_idx:09d}.png"),
        os.path.join(directory, f"{prefix}_epoch_*_batch_0_sample_{sample_idx}.png"),
    ]
    for pattern in patterns:
        matches = sorted(glob.glob(pattern))
        if matches:
            return matches[-1]
    raise FileNotFoundError(f"No match for any of: {patterns}")


def load_gt_or_recon_from_compare(directory: str, sample_idx: int, which: str) -> Image.Image:
    compare_path = os.path.join(directory, f"compare_sample_{sample_idx}.png")
    if not os.path.exists(compare_path):
        raise FileNotFoundError(compare_path)
    img = Image.open(compare_path).convert("RGB")
    w, h = img.size
    mid = w // 2
    if which == "gt":
        return img.crop((0, 0, mid, h))
    return img.crop((mid, 0, w, h))


def load_panel_image(directory: str, prefix: str, sample_idx: int) -> Image.Image:
    try:
        return Image.open(pick_image(directory, prefix, sample_idx)).convert("RGB")
    except FileNotFoundError:
        if prefix in {"gt", "recon"}:
            return load_gt_or_recon_from_compare(directory, sample_idx, prefix)
        raise


def load_summary(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def fmt(v):
    return f"{float(v):.4f}"


def summary_lines(label: str, row):
    keys = [
        ("lane_indexed_l1_mean", "lane_idx_l1"),
        ("lane_nn_l1_mean", "lane_nn_l1"),
        ("lane_unique_matches_mean", "unique_matches"),
        ("lane_recon_length_mean", "recon_len"),
        ("agent_position_l2_mean", "agent_pos_l2"),
    ]
    lines = [label]
    for key, short in keys:
        if key in row:
            lines.append(f"{short}: {fmt(row[key])}")
    return lines


def draw_text(draw, xy, text, font, fill=(20, 20, 20)):
    draw.text(xy, text, font=font, fill=fill)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt-dir", required=True)
    ap.add_argument("--sampled-dir", required=True)
    ap.add_argument("--mu-dir", required=True)
    ap.add_argument("--det-summary", required=False)
    ap.add_argument("--sampled-summary", required=True)
    ap.add_argument("--mu-summary", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--num-samples", type=int, default=4)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    det_summary = load_summary(args.det_summary) if args.det_summary else None
    sampled_summary = load_summary(args.sampled_summary)
    mu_summary = load_summary(args.mu_summary)

    sample_images = []
    for i in range(args.num_samples):
        gt = load_panel_image(args.gt_dir, "gt", i)
        sampled = load_panel_image(args.sampled_dir, "recon", i)
        mu = load_panel_image(args.mu_dir, "recon", i)
        sample_images.append((gt, sampled, mu))

    font = ImageFont.load_default()
    title_h = 36
    pad = 16
    col_gap = 16
    row_gap = 24

    w, h = sample_images[0][0].size
    cols = 3
    board_w = pad * 2 + cols * w + (cols - 1) * col_gap
    board_h = pad * 2 + title_h + args.num_samples * h + (args.num_samples - 1) * row_gap
    board = Image.new("RGB", (board_w, board_h), (250, 250, 248))
    draw = ImageDraw.Draw(board)

    headers = ["Ground Truth", "Stochastic AE (sampled)", "Stochastic AE (mu)"]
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

    board_path = out_dir / "ae_stochastic_focus_board.png"
    board.save(board_path)

    card_w = 1000
    card_h = 420
    card = Image.new("RGB", (card_w, card_h), (252, 252, 250))
    draw = ImageDraw.Draw(card)
    draw_text(draw, (24, 20), "AE Eval Metrics On Same 4 Tianjin Samples", font)
    draw_text(draw, (24, 44), "These are debug-eval reconstruction metrics, not training-loss snapshots.", font, fill=(80, 80, 80))

    x_cols = [24, 345, 666]
    y = 90
    columns = []
    if det_summary is not None:
        columns.append(("Det baseline", det_summary))
    columns.extend([
        ("Stochastic sampled", sampled_summary),
        ("Stochastic mu", mu_summary),
    ])
    for x, (label, summary) in zip(x_cols, columns):
        y = 90
        for line in summary_lines(label, summary):
            draw_text(draw, (x, y), line, font)
            y += 22

    notes = [
        "Lower lane_idx_l1 and lane_nn_l1 are better.",
        "Higher unique_matches suggests less collapse onto a few lane slots.",
        "The mu decode is usually the fairest qualitative view of a stochastic AE.",
    ]
    y = 310
    for line in notes:
        draw_text(draw, (24, y), line, font, fill=(60, 60, 60))
        y += 22

    card_path = out_dir / "ae_stochastic_focus_metrics.png"
    card.save(card_path)

    print(board_path)
    print(card_path)


if __name__ == "__main__":
    main()
