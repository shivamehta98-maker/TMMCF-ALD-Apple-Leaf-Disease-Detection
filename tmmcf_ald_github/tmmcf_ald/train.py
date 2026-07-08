"""Training loop for TMMCF-ALD."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

from .constants import DISEASE_CLASSES
from .data import AppleLeafMultimodalDataset, create_loaders
from .losses import TMMCFLoss
from .metrics import classification_metrics
from .model import build_model_from_config
from .utils import count_parameters, ensure_dir, get_device, save_json, set_seed


def make_optimizer(model: torch.nn.Module, config: Dict) -> torch.optim.Optimizer:
    training = config.get("training", {})
    return torch.optim.AdamW(
        model.parameters(),
        lr=float(training.get("learning_rate", 1e-4)),
        weight_decay=float(training.get("weight_decay", 0.05)),
    )


def make_scheduler(optimizer: torch.optim.Optimizer, config: Dict, epochs: int):
    if config.get("training", {}).get("scheduler", "cosine").lower() == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    return None


def move_batch(batch: Dict, device: torch.device) -> Dict:
    moved = {}
    for key, value in batch.items():
        moved[key] = value.to(device) if torch.is_tensor(value) else value
    return moved


def train_one_epoch(model, loader, criterion, optimizer, device, scaler=None, mixed_precision=True) -> Dict[str, float]:
    model.train()
    running = []
    for batch in tqdm(loader, desc="train", leave=False):
        batch = move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        if mixed_precision and device.type == "cuda":
            with autocast():
                outputs = model(batch["image"], batch["env"], batch["moderators"])
                losses = criterion(outputs, batch)
            scaler.scale(losses["loss"]).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(batch["image"], batch["env"], batch["moderators"])
            losses = criterion(outputs, batch)
            losses["loss"].backward()
            optimizer.step()
        running.append(float(losses["loss"].detach().cpu().item()))
    return {"loss": float(np.mean(running)) if running else 0.0}


@torch.no_grad()
def validate(model, loader, criterion, device) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    model.eval()
    losses = []
    y_true, y_pred, y_prob = [], [], []
    sev_true, sev_pred = [], []
    for batch in tqdm(loader, desc="valid", leave=False):
        batch = move_batch(batch, device)
        outputs = model(batch["image"], batch["env"], batch["moderators"])
        loss_dict = criterion(outputs, batch)
        losses.append(float(loss_dict["loss"].detach().cpu().item()))
        prob = torch.softmax(outputs["disease_logits"], dim=1)
        pred = prob.argmax(dim=1)
        sev = outputs["severity_logits"].argmax(dim=1)
        y_true.extend(batch["disease"].detach().cpu().numpy().tolist())
        y_pred.extend(pred.detach().cpu().numpy().tolist())
        y_prob.extend(prob.detach().cpu().numpy().tolist())
        sev_true.extend(batch["severity"].detach().cpu().numpy().tolist())
        sev_pred.extend(sev.detach().cpu().numpy().tolist())
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_prob = np.asarray(y_prob)
    metrics = classification_metrics(y_true, y_pred, y_prob)
    metrics["loss"] = float(np.mean(losses)) if losses else 0.0
    arrays = {"y_true": y_true, "y_pred": y_pred, "y_prob": y_prob, "severity_true": np.asarray(sev_true), "severity_pred": np.asarray(sev_pred)}
    return metrics, arrays


def run_fold(config: Dict, fold_id: int, train_idx: np.ndarray, val_idx: np.ndarray, output_dir: Path) -> Dict[str, float]:
    device = get_device()
    training = config.get("training", {})
    model_cfg = config.get("model", {})
    dataset = AppleLeafMultimodalDataset(
        metadata_csv=config["metadata"],
        image_root=config.get("image_root", "."),
        image_size=int(model_cfg.get("image_size", 224)),
        train=True,
        augmentation=config.get("augmentation", {}),
        env_days=int(model_cfg.get("env_days", 14)),
    )
    val_dataset = AppleLeafMultimodalDataset(
        metadata_csv=config["metadata"],
        image_root=config.get("image_root", "."),
        image_size=int(model_cfg.get("image_size", 224)),
        train=False,
        augmentation={},
        env_days=int(model_cfg.get("env_days", 14)),
    )
    train_loader, _ = create_loaders(
        dataset,
        train_idx,
        val_idx,
        batch_size=int(training.get("batch_size", 32)),
        num_workers=int(training.get("num_workers", 4)),
    )
    _, val_loader = create_loaders(
        val_dataset,
        train_idx,
        val_idx,
        batch_size=int(training.get("batch_size", 32)),
        num_workers=int(training.get("num_workers", 4)),
    )
    model = build_model_from_config(config).to(device)
    criterion = TMMCFLoss(
        class_weight=float(training.get("class_loss_weight", 1.0)),
        severity_weight=float(training.get("severity_loss_weight", 0.6)),
        mediator_weight=float(training.get("mediator_loss_weight", 0.1)),
        causal_weight=float(training.get("causal_loss_weight", 0.05)),
    )
    optimizer = make_optimizer(model, config)
    epochs = int(training.get("epochs", 100))
    scheduler = make_scheduler(optimizer, config, epochs)
    scaler = GradScaler(enabled=(training.get("mixed_precision", True) and device.type == "cuda"))
    fold_dir = ensure_dir(output_dir / f"fold_{fold_id}")
    best_metric = -1.0
    best_metrics = {}
    no_improve = 0
    patience = int(training.get("patience", 20))
    history: List[Dict] = []
    print(f"Fold {fold_id}: parameters={count_parameters(model):,}, device={device}")
    for epoch in range(1, epochs + 1):
        train_log = train_one_epoch(model, train_loader, criterion, optimizer, device, scaler=scaler, mixed_precision=bool(training.get("mixed_precision", True)))
        val_log, arrays = validate(model, val_loader, criterion, device)
        if scheduler is not None:
            scheduler.step()
        row = {"epoch": epoch, "train_loss": train_log["loss"], **{f"val_{k}": v for k, v in val_log.items()}}
        history.append(row)
        metric = val_log.get("macro_f1", 0.0)
        print(f"Fold {fold_id} Epoch {epoch:03d}: train_loss={train_log['loss']:.4f} val_acc={val_log['accuracy']:.4f} val_f1={val_log['macro_f1']:.4f}")
        if metric > best_metric:
            best_metric = metric
            best_metrics = val_log
            no_improve = 0
            torch.save({"model_state": model.state_dict(), "config": config, "metrics": val_log, "fold": fold_id}, fold_dir / "best_model.pt")
            np.savez(fold_dir / "validation_predictions.npz", **arrays)
        else:
            no_improve += 1
        pd.DataFrame(history).to_csv(fold_dir / "history.csv", index=False)
        if no_improve >= patience:
            print(f"Fold {fold_id}: early stopping after {epoch} epochs.")
            break
    save_json(best_metrics, fold_dir / "best_metrics.json")
    return best_metrics


def run_cross_validation(config: Dict) -> Dict[str, float]:
    set_seed(int(config.get("seed", 42)))
    output_dir = ensure_dir(config.get("output_dir", "outputs/tmmcf_ald_run"))
    df = pd.read_csv(config["metadata"])
    dataset_tmp = AppleLeafMultimodalDataset(config["metadata"], config.get("image_root", "."), train=False)
    labels = dataset_tmp.df["disease_id"].values
    folds = int(config.get("training", {}).get("folds", 5))
    requested_fold = config.get("training", {}).get("fold", "all")
    if folds <= 1:
        train_idx, val_idx = train_test_split(np.arange(len(df)), test_size=0.2, stratify=labels, random_state=int(config.get("seed", 42)))
        metrics = run_fold(config, 1, train_idx, val_idx, output_dir)
        return metrics
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=int(config.get("seed", 42)))
    all_metrics = []
    for fold_id, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(labels)), labels), start=1):
        if requested_fold != "all" and int(requested_fold) != fold_id:
            continue
        metrics = run_fold(config, fold_id, train_idx, val_idx, output_dir)
        all_metrics.append(metrics)
    summary = {}
    if all_metrics:
        keys = sorted(all_metrics[0].keys())
        for key in keys:
            values = [m[key] for m in all_metrics if isinstance(m.get(key), (int, float))]
            if values:
                summary[f"{key}_mean"] = float(np.mean(values))
                summary[f"{key}_std"] = float(np.std(values))
    save_json(summary, output_dir / "cross_validation_summary.json")
    return summary
