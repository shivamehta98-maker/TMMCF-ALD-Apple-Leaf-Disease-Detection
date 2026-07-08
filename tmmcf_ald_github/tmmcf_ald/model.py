"""TMMCF-ALD model implementation.

The model follows the paper design:
Swin Transformer visual encoder + GRU temporal environmental encoder + mediator estimation
+ moderator-aware causal attention + dual disease/severity heads.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class TinyVisualEncoder(nn.Module):
    """Lightweight fallback encoder for smoke tests and low-resource machines."""

    def __init__(self, out_dim: int = 256) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.GELU(),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Linear(256, out_dim)
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)
        pooled = self.pool(feat).flatten(1)
        return self.proj(pooled)


def build_visual_encoder(backbone: str = "swin_t", pretrained: bool = False) -> Tuple[nn.Module, int]:
    backbone = backbone.lower()
    if backbone == "tiny_cnn":
        encoder = TinyVisualEncoder(out_dim=256)
        return encoder, encoder.out_dim
    if backbone == "swin_t":
        try:
            from torchvision.models import Swin_T_Weights, swin_t

            weights = Swin_T_Weights.DEFAULT if pretrained else None
            model = swin_t(weights=weights)
            out_dim = model.head.in_features
            model.head = nn.Identity()
            return model, out_dim
        except Exception as exc:  # pragma: no cover - depends on torchvision version
            print(f"[Warning] torchvision Swin-T unavailable ({exc}). Falling back to TinyVisualEncoder.")
            encoder = TinyVisualEncoder(out_dim=256)
            return encoder, encoder.out_dim
    raise ValueError(f"Unsupported visual_backbone: {backbone}")


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.3, final_activation: str | None = None):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )
        self.final_activation = final_activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.net(x)
        if self.final_activation == "sigmoid":
            return torch.sigmoid(x)
        if self.final_activation == "softplus":
            return F.softplus(x)
        return x


@dataclass
class TMMCFOutput:
    disease_logits: torch.Tensor
    severity_logits: torch.Tensor
    mediators: torch.Tensor
    moderator_weights: torch.Tensor
    adjusted_causal_effects: torch.Tensor
    fused_features: torch.Tensor


class TMMCFALDModel(nn.Module):
    """Temporal Mediator–Moderator Causal Framework for Apple Leaf Disease Diagnosis."""

    def __init__(
        self,
        visual_backbone: str = "swin_t",
        pretrained: bool = False,
        env_features: int = 7,
        gru_hidden: int = 128,
        mediator_dim: int = 5,
        moderator_dim: int = 7,
        moderator_hidden: int = 64,
        num_classes: int = 4,
        severity_classes: int = 3,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.visual_encoder, visual_dim = build_visual_encoder(visual_backbone, pretrained=pretrained)
        self.visual_dim = visual_dim
        self.env_encoder = nn.GRU(
            input_size=env_features,
            hidden_size=gru_hidden,
            batch_first=True,
            bidirectional=False,
        )
        self.env_norm = nn.LayerNorm(gru_hidden)
        self.visual_norm = nn.LayerNorm(visual_dim)

        mediator_in = visual_dim + gru_hidden
        self.mediator_net = MLP(mediator_in, max(256, mediator_in // 2), mediator_dim, dropout, final_activation="sigmoid")

        causal_in = gru_hidden + mediator_dim
        self.causal_net = MLP(causal_in, 128, mediator_dim, dropout, final_activation="softplus")

        self.moderator_encoder = nn.Sequential(
            nn.Linear(moderator_dim, moderator_hidden),
            nn.LayerNorm(moderator_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.moderator_attention = nn.Linear(moderator_hidden, mediator_dim)

        fusion_dim = visual_dim + gru_hidden + mediator_dim + mediator_dim + moderator_hidden
        self.fusion_norm = nn.LayerNorm(fusion_dim)
        self.shared = nn.Sequential(
            nn.Linear(fusion_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.disease_head = nn.Linear(256, num_classes)
        self.severity_head = nn.Linear(256, severity_classes)

    def encode_environment(self, env: torch.Tensor) -> torch.Tensor:
        _, hidden = self.env_encoder(env)
        hidden = hidden[-1]
        return self.env_norm(hidden)

    def forward(self, image: torch.Tensor, env: torch.Tensor, moderators: torch.Tensor) -> Dict[str, torch.Tensor]:
        visual = self.visual_norm(self.visual_encoder(image))
        env_feat = self.encode_environment(env)
        mediator_input = torch.cat([visual, env_feat], dim=1)
        mediators = self.mediator_net(mediator_input)
        causal_raw = self.causal_net(torch.cat([env_feat, mediators], dim=1))
        mod_feat = self.moderator_encoder(moderators)
        moderator_weights = torch.sigmoid(self.moderator_attention(mod_feat))
        adjusted_causal_effects = causal_raw * (1.0 + moderator_weights)
        fused = torch.cat([visual, env_feat, mediators, adjusted_causal_effects, mod_feat], dim=1)
        fused = self.fusion_norm(fused)
        shared = self.shared(fused)
        disease_logits = self.disease_head(shared)
        severity_logits = self.severity_head(shared)
        return {
            "disease_logits": disease_logits,
            "severity_logits": severity_logits,
            "mediators": mediators,
            "moderator_weights": moderator_weights,
            "adjusted_causal_effects": adjusted_causal_effects,
            "fused_features": fused,
        }


def build_model_from_config(config: Dict) -> TMMCFALDModel:
    model_cfg = config.get("model", config)
    return TMMCFALDModel(
        visual_backbone=model_cfg.get("visual_backbone", "swin_t"),
        pretrained=bool(model_cfg.get("pretrained", False)),
        env_features=int(model_cfg.get("env_features", 7)),
        gru_hidden=int(model_cfg.get("gru_hidden", 128)),
        mediator_dim=int(model_cfg.get("mediator_dim", 5)),
        moderator_dim=int(model_cfg.get("moderator_dim", 7)),
        moderator_hidden=int(model_cfg.get("moderator_hidden", 64)),
        num_classes=int(model_cfg.get("num_classes", 4)),
        severity_classes=int(model_cfg.get("severity_classes", 3)),
        dropout=float(model_cfg.get("dropout", 0.3)),
    )
