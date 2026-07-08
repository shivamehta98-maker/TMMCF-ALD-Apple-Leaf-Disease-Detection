"""Temperature scaling and calibration metrics."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class CalibrationStats:
    ece: float
    mce: float
    brier_score: float


def softmax_np(logits: np.ndarray) -> np.ndarray:
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


def calibration_error(y_true: np.ndarray, prob: np.ndarray, n_bins: int = 15) -> CalibrationStats:
    confidence = prob.max(axis=1)
    prediction = prob.argmax(axis=1)
    correct = (prediction == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    for start, end in zip(bins[:-1], bins[1:]):
        mask = (confidence > start) & (confidence <= end)
        if mask.sum() == 0:
            continue
        acc = correct[mask].mean()
        conf = confidence[mask].mean()
        gap = abs(acc - conf)
        ece += gap * mask.mean()
        mce = max(mce, gap)
    one_hot = np.zeros_like(prob)
    one_hot[np.arange(len(y_true)), y_true] = 1.0
    brier = np.mean(np.sum((prob - one_hot) ** 2, axis=1))
    return CalibrationStats(float(ece), float(mce), float(brier))


class TemperatureScaler(nn.Module):
    """Single-parameter temperature scaling for logits."""

    def __init__(self) -> None:
        super().__init__()
        self.log_temperature = nn.Parameter(torch.zeros(1))

    @property
    def temperature(self) -> torch.Tensor:
        return torch.exp(self.log_temperature).clamp(min=0.05, max=10.0)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature

    def fit(self, logits: torch.Tensor, labels: torch.Tensor, max_iter: int = 100) -> float:
        self.train()
        optimizer = torch.optim.LBFGS([self.log_temperature], lr=0.1, max_iter=max_iter)

        def closure():
            optimizer.zero_grad()
            loss = F.cross_entropy(self.forward(logits), labels)
            loss.backward()
            return loss

        optimizer.step(closure)
        return float(self.temperature.detach().cpu().item())
