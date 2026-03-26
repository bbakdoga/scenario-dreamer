#!/usr/bin/env python3

import argparse
import os
import traceback

import torch


def _select_cfg_for_autoencoder(cfg):
    # Mirrors train.py behavior.
    from omegaconf import OmegaConf

    dataset_name = cfg.dataset_name.name
    cfg = cfg.ae
    OmegaConf.set_struct(cfg, False)
    cfg.dataset_name = dataset_name
    OmegaConf.set_struct(cfg, True)
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Run a single forward pass of the autoencoder on one batch (no training), to localize encoding/data issues."
    )
    ap.add_argument(
        "--overrides",
        nargs="*",
        default=[],
        help="Hydra overrides, e.g. model_name=autoencoder dataset_name=sind ae.datamodule.num_workers=0",
    )
    ap.add_argument("--device", type=str, default=None, help="cuda, cuda:0, or cpu. Default: auto")
    ap.add_argument("--split", type=str, default="train", choices=["train", "val", "test"])
    args = ap.parse_args()

    from cfgs.config import CONFIG_PATH
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate

    # Reasonable defaults for a non-hanging smoke test.
    overrides = list(args.overrides)
    if not any(s.startswith("model_name=") for s in overrides):
        overrides.append("model_name=autoencoder")
    if not any(s.startswith("dataset_name=") for s in overrides):
        overrides.append("dataset_name=sind")

    # Keep batch tiny and deterministic.
    if not any(s.startswith("ae.datamodule.num_workers=") for s in overrides):
        overrides.append("ae.datamodule.num_workers=0")
    if not any(s.startswith("ae.datamodule.train_batch_size=") for s in overrides):
        overrides.append("ae.datamodule.train_batch_size=1")
    if not any(s.startswith("ae.datamodule.val_batch_size=") for s in overrides):
        overrides.append("ae.datamodule.val_batch_size=1")

    # Don’t require GPUs for the smoke test unless user asks.
    if not any(s.startswith("ae.train.accelerator=") for s in overrides):
        overrides.append("ae.train.accelerator=cpu")
    if not any(s.startswith("ae.train.devices=") for s in overrides):
        overrides.append("ae.train.devices=1")

    with initialize_config_dir(config_dir=CONFIG_PATH, version_base=None):
        cfg_root = compose(config_name="config", overrides=overrides)

    cfg = _select_cfg_for_autoencoder(cfg_root)

    device = args.device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print("device:", device)
    print("dataset_name:", cfg.dataset_name)
    print("dataset_path:", getattr(cfg.dataset, "dataset_path", None))
    print("split:", args.split)

    datamodule = instantiate(cfg.datamodule, dataset_cfg=cfg.dataset)

    # Some datamodules require setup().
    try:
        datamodule.setup("fit")
    except Exception:
        try:
            datamodule.setup(None)
        except Exception:
            pass

    if args.split == "train":
        dl = datamodule.train_dataloader()
    elif args.split == "val":
        dl = datamodule.val_dataloader()
    else:
        dl = datamodule.test_dataloader()

    batch = next(iter(dl))
    try:
        batch = batch.to(device)
    except Exception:
        # torch_geometric Batch supports .to(), but keep a soft fallback.
        pass

    from models.scenario_dreamer_autoencoder import ScenarioDreamerAutoEncoder

    model = ScenarioDreamerAutoEncoder(cfg)
    model = model.to(device)
    model.eval()

    with torch.no_grad():
        out = model.model.forward(batch)

    # The internal AutoEncoder.forward returns a tuple; just print shapes.
    print("forward_ok: True")
    if isinstance(out, (tuple, list)):
        for i, x in enumerate(out):
            if torch.is_tensor(x):
                print(f"out[{i}]:", tuple(x.shape), x.dtype, "finite=", bool(torch.isfinite(x).all()))
            else:
                print(f"out[{i}]:", type(x))
    else:
        print("out:", type(out))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
