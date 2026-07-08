#!/usr/bin/env python
"""Create a tiny synthetic dataset and run a smoke test."""
from __future__ import annotations

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from tmmcf_ald.constants import DISEASE_CLASSES, ENV_DAYS, ENV_VARIABLES, MODERATOR_COLUMNS
from tmmcf_ald.train import run_cross_validation


def make_leaf_image(path: Path, label_id: int, rng: np.random.Generator, size: int = 224):
    img = Image.new("RGB", (size, size), (235, 240, 230))
    draw = ImageDraw.Draw(img)
    base_colors = [(80, 150, 70), (120, 130, 45), (145, 115, 45), (95, 95, 45)]
    leaf_color = base_colors[label_id]
    bbox = [30, 20, size - 30, size - 20]
    draw.ellipse(bbox, fill=leaf_color)
    draw.line([size // 2, 30, size // 2, size - 30], fill=(45, 90, 35), width=3)
    for _ in range(5 + label_id * 4):
        x = int(rng.integers(50, size - 50))
        y = int(rng.integers(45, size - 45))
        r = int(rng.integers(3, 10 + label_id * 2))
        spot_color = [(70, 140, 70), (70, 55, 30), (180, 95, 20), (50, 40, 25)][label_id]
        draw.ellipse([x-r, y-r, x+r, y+r], fill=spot_color)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", default="outputs/demo")
    parser.add_argument("--epochs", type=int, default=1)
    args = parser.parse_args()
    work = Path(args.work_dir)
    image_root = work / "images"
    rng = np.random.default_rng(42)
    rows = []
    n_per_class = 8
    for label_id, label in enumerate(DISEASE_CLASSES):
        for i in range(n_per_class):
            rel = Path(label) / f"{i:03d}.png"
            make_leaf_image(image_root / rel, label_id, rng)
            row = {"image_path": str(rel), "disease_label": label, "severity_label": ["Mild", "Moderate", "Severe"][min(label_id, 2)]}
            for var in ENV_VARIABLES:
                center = 10 + label_id * 2 + rng.normal()
                for day in range(1, ENV_DAYS + 1):
                    row[f"{var}_{day}"] = float(center + rng.normal(0, 0.5))
            for col in MODERATOR_COLUMNS:
                row[col] = int(rng.integers(0, 3))
            rows.append(row)
    metadata = work / "metadata.csv"
    metadata.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(metadata, index=False)
    config = {
        "seed": 42,
        "metadata": str(metadata),
        "image_root": str(image_root),
        "output_dir": str(work / "run"),
        "model": {
            "visual_backbone": "tiny_cnn",
            "image_size": 96,
            "num_classes": 4,
            "severity_classes": 3,
            "env_features": 7,
            "env_days": 14,
            "gru_hidden": 32,
            "mediator_dim": 5,
            "moderator_dim": 7,
            "moderator_hidden": 16,
            "dropout": 0.1,
            "pretrained": False,
        },
        "training": {
            "epochs": args.epochs,
            "batch_size": 8,
            "learning_rate": 1e-3,
            "weight_decay": 1e-4,
            "folds": 2,
            "fold": "1",
            "num_workers": 0,
            "mixed_precision": False,
            "patience": 5,
            "class_loss_weight": 1.0,
            "severity_loss_weight": 0.5,
            "mediator_loss_weight": 0.1,
            "causal_loss_weight": 0.05,
        },
        "augmentation": {"horizontal_flip": True, "vertical_flip": False, "rotation_degrees": 10, "color_jitter": True},
    }
    summary = run_cross_validation(config)
    print("Smoke test complete:", summary)


if __name__ == "__main__":
    main()
