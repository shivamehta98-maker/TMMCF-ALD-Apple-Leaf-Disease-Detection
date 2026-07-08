"""Explainability utilities for TMMCF-ALD.

For transformer models, this module provides gradient saliency heatmaps that can be used
as a lightweight Grad-CAM-style visual explanation. For CNN fallback models, the heatmap
still highlights disease-relevant regions through input gradients.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from .data import build_transforms


def denormalize_tensor(image_tensor: torch.Tensor) -> np.ndarray:
    mean = torch.tensor([0.485, 0.456, 0.406], device=image_tensor.device).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=image_tensor.device).view(3, 1, 1)
    x = image_tensor * std + mean
    x = x.clamp(0, 1).detach().cpu().permute(1, 2, 0).numpy()
    return (x * 255).astype(np.uint8)


def saliency_heatmap(model, image_tensor, env_tensor, moderators_tensor, class_index=None):
    model.eval()
    image = image_tensor.clone().detach().requires_grad_(True)
    out = model(image, env_tensor, moderators_tensor)
    logits = out["disease_logits"]
    if class_index is None:
        class_index = int(logits.argmax(dim=1).item())
    score = logits[:, class_index].sum()
    model.zero_grad(set_to_none=True)
    score.backward()
    grad = image.grad.detach().abs().mean(dim=1)[0]
    grad = grad - grad.min()
    grad = grad / (grad.max() + 1e-8)
    return grad.detach().cpu().numpy(), class_index


def save_overlay(image_tensor, heatmap, output_path: str | Path, alpha: float = 0.40):
    original = denormalize_tensor(image_tensor.detach().cpu())
    heat = cv2.resize(heatmap, (original.shape[1], original.shape[0]))
    heat_rgb = cv2.applyColorMap(np.uint8(255 * heat), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(original[:, :, ::-1], 1 - alpha, heat_rgb, alpha, 0)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), overlay)


def explain_image(model, image_path: str | Path, output_path: str | Path, image_size: int = 224, device: str | torch.device = "cpu"):
    device = torch.device(device)
    image = Image.open(image_path).convert("RGB")
    transform = build_transforms(image_size=image_size, train=False)
    image_tensor = transform(image).unsqueeze(0).to(device)
    env = torch.zeros((1, 14, 7), dtype=torch.float32, device=device)
    moderators = torch.zeros((1, 7), dtype=torch.float32, device=device)
    heatmap, class_idx = saliency_heatmap(model, image_tensor, env, moderators)
    save_overlay(image_tensor[0], heatmap, output_path)
    return class_idx
