"""Loss functions for TMMCF-ALD."""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class TMMCFLoss(nn.Module):
    """Composite loss: classification + severity + mediator + causal consistency."""

    def __init__(
        self,
        class_weight: float = 1.0,
        severity_weight: float = 0.6,
        mediator_weight: float = 0.1,
        causal_weight: float = 0.05,
    ) -> None:
        super().__init__()
        self.class_weight = class_weight
        self.severity_weight = severity_weight
        self.mediator_weight = mediator_weight
        self.causal_weight = causal_weight
        self.ce = nn.CrossEntropyLoss()
        self.severity_ce = nn.CrossEntropyLoss(ignore_index=-1)

    def forward(self, outputs: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        disease_loss = self.ce(outputs["disease_logits"], batch["disease"])
        severity_loss = self.severity_ce(outputs["severity_logits"], batch["severity"])
        # Soft biological consistency prior: mediator values should be bounded and not collapse.
        mediators = outputs["mediators"]
        mediator_variance_loss = torch.relu(0.02 - mediators.var(dim=0).mean())
        # Causal consistency: adjusted effects should remain smooth and non-explosive.
        causal = outputs["adjusted_causal_effects"]
        causal_loss = torch.mean(torch.square(causal)) * 0.01
        total = (
            self.class_weight * disease_loss
            + self.severity_weight * severity_loss
            + self.mediator_weight * mediator_variance_loss
            + self.causal_weight * causal_loss
        )
        return {
            "loss": total,
            "classification_loss": disease_loss.detach(),
            "severity_loss": severity_loss.detach(),
            "mediator_loss": mediator_variance_loss.detach(),
            "causal_loss": causal_loss.detach(),
        }
