"""Dataset and dataloader utilities for TMMCF-ALD."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms

from .constants import (
    DISEASE_CLASSES,
    ENV_DAYS,
    ENV_VARIABLES,
    LABEL_ALIASES,
    MODERATOR_COLUMNS,
    SEVERITY_ALIASES,
    SEVERITY_CLASSES,
)


def normalize_text(value: object) -> str:
    return str(value).strip().lower().replace("-", " ").replace("_", " ")


def disease_to_id(value: object) -> int:
    if pd.isna(value):
        raise ValueError("Missing disease_label in metadata")
    if isinstance(value, (int, np.integer)):
        return int(value)
    text = normalize_text(value)
    if text.isdigit():
        return int(text)
    compact = text.replace(" ", "_")
    if text in LABEL_ALIASES:
        return LABEL_ALIASES[text]
    if compact in LABEL_ALIASES:
        return LABEL_ALIASES[compact]
    for idx, name in enumerate(DISEASE_CLASSES):
        if text == normalize_text(name):
            return idx
    raise ValueError(f"Unknown disease label: {value}")


def severity_to_id(value: object) -> int:
    if value is None or pd.isna(value) or str(value).strip() == "":
        return -1
    if isinstance(value, (int, np.integer)):
        return int(value)
    text = normalize_text(value)
    if text.isdigit():
        return int(text)
    if text in SEVERITY_ALIASES:
        return SEVERITY_ALIASES[text]
    for idx, name in enumerate(SEVERITY_CLASSES):
        if text == normalize_text(name):
            return idx
    return -1


def build_transforms(image_size: int = 224, train: bool = True, augmentation: Optional[Dict] = None):
    augmentation = augmentation or {}
    ops: List = []
    if train:
        if augmentation.get("rotation_degrees", 0):
            ops.append(transforms.RandomRotation(float(augmentation["rotation_degrees"])))
        if augmentation.get("horizontal_flip", True):
            ops.append(transforms.RandomHorizontalFlip())
        if augmentation.get("vertical_flip", True):
            ops.append(transforms.RandomVerticalFlip())
        if augmentation.get("color_jitter", True):
            ops.append(transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02))
    ops.extend([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return transforms.Compose(ops)


class AppleLeafMultimodalDataset(Dataset):
    """Apple leaf multimodal dataset.

    The dataset can be used with image-only metadata or full multimodal metadata.
    Missing environmental, severity, and moderator fields are replaced with safe placeholders
    so the same code remains runnable without editing Python scripts.
    """

    def __init__(
        self,
        metadata_csv: str | Path,
        image_root: str | Path = ".",
        image_size: int = 224,
        train: bool = True,
        augmentation: Optional[Dict] = None,
        env_days: int = ENV_DAYS,
        env_vars: Iterable[str] = ENV_VARIABLES,
    ) -> None:
        self.metadata_csv = Path(metadata_csv)
        self.image_root = Path(image_root)
        if not self.metadata_csv.exists():
            raise FileNotFoundError(f"Metadata CSV not found: {self.metadata_csv}")
        self.df = pd.read_csv(self.metadata_csv)
        if "image_path" not in self.df.columns:
            raise ValueError("Metadata must contain an 'image_path' column")
        if "disease_label" not in self.df.columns:
            raise ValueError("Metadata must contain a 'disease_label' column")
        self.env_days = int(env_days)
        self.env_vars = list(env_vars)
        self.transform = build_transforms(image_size=image_size, train=train, augmentation=augmentation)
        self._prepare_labels()
        self._prepare_moderators()

    def _prepare_labels(self) -> None:
        self.df["disease_id"] = self.df["disease_label"].apply(disease_to_id)
        if "severity_label" in self.df.columns:
            self.df["severity_id"] = self.df["severity_label"].apply(severity_to_id)
        else:
            self.df["severity_id"] = -1

    def _prepare_moderators(self) -> None:
        for col in MODERATOR_COLUMNS:
            if col not in self.df.columns:
                self.df[col] = 0
            if not np.issubdtype(self.df[col].dtype, np.number):
                self.df[col] = pd.factorize(self.df[col].astype(str))[0]
        self.df[MODERATOR_COLUMNS] = self.df[MODERATOR_COLUMNS].fillna(0)

    def __len__(self) -> int:
        return len(self.df)

    def _image_path(self, value: object) -> Path:
        path = Path(str(value))
        return path if path.is_absolute() else self.image_root / path

    def _read_environment(self, row: pd.Series) -> torch.Tensor:
        env = np.zeros((self.env_days, len(self.env_vars)), dtype=np.float32)
        for v_idx, var in enumerate(self.env_vars):
            for day in range(1, self.env_days + 1):
                col = f"{var}_{day}"
                if col in row.index and not pd.isna(row[col]):
                    env[day - 1, v_idx] = float(row[col])
        # z-score per variable for each sample if values are available
        std = env.std(axis=0, keepdims=True)
        mean = env.mean(axis=0, keepdims=True)
        mask = std > 1e-6
        env[:, mask.squeeze(0)] = (env[:, mask.squeeze(0)] - mean[:, mask.squeeze(0)]) / std[:, mask.squeeze(0)]
        return torch.from_numpy(env)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        path = self._image_path(row["image_path"])
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")
        image = Image.open(path).convert("RGB")
        image = self.transform(image)
        disease = torch.tensor(int(row["disease_id"]), dtype=torch.long)
        severity = torch.tensor(int(row["severity_id"]), dtype=torch.long)
        env = self._read_environment(row)
        moderators = torch.tensor(row[MODERATOR_COLUMNS].astype(float).values, dtype=torch.float32)
        return {
            "image": image,
            "env": env,
            "moderators": moderators,
            "disease": disease,
            "severity": severity,
            "path": str(path),
        }


def create_loaders(
    dataset: AppleLeafMultimodalDataset,
    train_indices: np.ndarray,
    val_indices: np.ndarray,
    batch_size: int = 32,
    num_workers: int = 4,
) -> Tuple[DataLoader, DataLoader]:
    train_loader = DataLoader(
        Subset(dataset, train_indices),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        Subset(dataset, val_indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader
