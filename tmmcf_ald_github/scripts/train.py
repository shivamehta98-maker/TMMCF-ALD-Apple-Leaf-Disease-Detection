#!/usr/bin/env python
"""Train TMMCF-ALD with configuration file and optional CLI overrides."""
from __future__ import annotations

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse

from tmmcf_ald.train import run_cross_validation
from tmmcf_ald.utils import read_yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/tmmcf_ald.yaml")
    parser.add_argument("--metadata", default=None)
    parser.add_argument("--image-root", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--fold", default=None)
    parser.add_argument("--visual-backbone", choices=["swin_t", "tiny_cnn"], default=None)
    args = parser.parse_args()
    config = read_yaml(args.config)
    if args.metadata:
        config["metadata"] = args.metadata
    if args.image_root:
        config["image_root"] = args.image_root
    if args.output_dir:
        config["output_dir"] = args.output_dir
    if args.epochs is not None:
        config.setdefault("training", {})["epochs"] = args.epochs
    if args.batch_size is not None:
        config.setdefault("training", {})["batch_size"] = args.batch_size
    if args.fold is not None:
        config.setdefault("training", {})["fold"] = args.fold
    if args.visual_backbone is not None:
        config.setdefault("model", {})["visual_backbone"] = args.visual_backbone
    summary = run_cross_validation(config)
    print(summary)


if __name__ == "__main__":
    main()
