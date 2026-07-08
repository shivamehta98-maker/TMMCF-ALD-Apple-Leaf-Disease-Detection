#!/usr/bin/env python
"""Build metadata CSV from an ImageFolder-style apple leaf dataset."""
from __future__ import annotations

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from tmmcf_ald.constants import ENV_DAYS, ENV_VARIABLES, LABEL_ALIASES, MODERATOR_COLUMNS
from tmmcf_ald.data import normalize_text

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def infer_label(path: Path) -> str:
    parent = normalize_text(path.parent.name)
    parent_key = parent.replace(" ", "_")
    if parent in LABEL_ALIASES or parent_key in LABEL_ALIASES:
        label_id = LABEL_ALIASES.get(parent, LABEL_ALIASES.get(parent_key))
        return ["Healthy", "Apple Scab", "Cedar Apple Rust", "Black Rot"][label_id]
    # Try grandparent/folder strings when datasets have nested names.
    full = normalize_text(" ".join(path.parts[-4:]))
    for key, label_id in LABEL_ALIASES.items():
        if key.replace("_", " ") in full:
            return ["Healthy", "Apple Scab", "Cedar Apple Rust", "Black Rot"][label_id]
    raise ValueError(f"Could not infer disease class from path: {path}")


def synthetic_auxiliary(label: str, rng: np.random.Generator) -> dict:
    # For smoke testing only; real experiments should use measured metadata.
    disease_shift = {"Healthy": 0.0, "Apple Scab": 1.0, "Cedar Apple Rust": 1.2, "Black Rot": 1.1}.get(label, 0.0)
    row = {}
    base = {
        "T": 22 + disease_shift,
        "RH": 60 + 7 * disease_shift,
        "RF": 1.0 + 0.6 * disease_shift,
        "LW": 5 + 1.4 * disease_shift,
        "SM": 42 - disease_shift,
        "SR": 430 - 8 * disease_shift,
        "WS": 2.0,
    }
    for var in ENV_VARIABLES:
        values = base[var] + rng.normal(0, 1.0, size=ENV_DAYS)
        for day, value in enumerate(values, start=1):
            row[f"{var}_{day}"] = round(float(value), 4)
    row["severity_label"] = "Mild" if label == "Healthy" else rng.choice(["Mild", "Moderate", "Severe"], p=[0.34, 0.36, 0.30])
    for col in MODERATOR_COLUMNS:
        row[col] = int(rng.integers(0, 3))
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--output", default="data/metadata.csv")
    parser.add_argument("--simulate-auxiliary", action="store_true", help="Create synthetic environmental/severity/moderator fields for demo only.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    image_root = Path(args.image_root)
    if not image_root.exists():
        raise FileNotFoundError(f"Image root not found: {image_root}")
    rng = np.random.default_rng(args.seed)
    rows = []
    for path in sorted(image_root.rglob("*")):
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        label = infer_label(path)
        row = {"image_path": str(path.relative_to(image_root)), "disease_label": label}
        if args.simulate_auxiliary:
            row.update(synthetic_auxiliary(label, rng))
        rows.append(row)
    if not rows:
        raise RuntimeError(f"No images found under {image_root}")
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Saved {len(rows)} metadata rows to {out}")
    if args.simulate_auxiliary:
        print("Synthetic auxiliary columns were generated for demo only. Replace them with real measurements for scientific training.")


if __name__ == "__main__":
    main()
