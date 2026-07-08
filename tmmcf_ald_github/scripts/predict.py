#!/usr/bin/env python
"""Predict disease and severity for a single apple leaf image."""
from __future__ import annotations

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
from pathlib import Path

import torch
from PIL import Image

from tmmcf_ald.constants import DISEASE_CLASSES, SEVERITY_CLASSES
from tmmcf_ald.data import build_transforms
from tmmcf_ald.explainability import saliency_heatmap, save_overlay
from tmmcf_ald.model import build_model_from_config
from tmmcf_ald.utils import get_device


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--output-heatmap", default=None)
    args = parser.parse_args()
    device = get_device()
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    config = checkpoint.get("config", {})
    model = build_model_from_config(config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    image_size = int(config.get("model", {}).get("image_size", 224))
    transform = build_transforms(image_size=image_size, train=False)
    image = Image.open(args.image).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)
    env = torch.zeros((1, int(config.get("model", {}).get("env_days", 14)), int(config.get("model", {}).get("env_features", 7))), device=device)
    moderators = torch.zeros((1, int(config.get("model", {}).get("moderator_dim", 7))), device=device)
    with torch.no_grad():
        out = model(image_tensor, env, moderators)
        disease_prob = torch.softmax(out["disease_logits"], dim=1)[0]
        severity_prob = torch.softmax(out["severity_logits"], dim=1)[0]
    disease_idx = int(disease_prob.argmax().item())
    severity_idx = int(severity_prob.argmax().item())
    print({
        "disease": DISEASE_CLASSES[disease_idx],
        "disease_confidence": float(disease_prob[disease_idx].item()),
        "severity": SEVERITY_CLASSES[severity_idx],
        "severity_confidence": float(severity_prob[severity_idx].item()),
    })
    if args.output_heatmap:
        heatmap, _ = saliency_heatmap(model, image_tensor, env, moderators, class_index=disease_idx)
        save_overlay(image_tensor[0], heatmap, args.output_heatmap)
        print(f"Saved explanation heatmap to {args.output_heatmap}")


if __name__ == "__main__":
    main()
