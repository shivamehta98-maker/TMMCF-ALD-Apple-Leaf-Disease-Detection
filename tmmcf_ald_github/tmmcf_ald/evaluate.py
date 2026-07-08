"""Evaluation helpers for saved TMMCF-ALD checkpoints."""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .calibration import TemperatureScaler, calibration_error, softmax_np
from .constants import DISEASE_CLASSES, SEVERITY_CLASSES
from .data import AppleLeafMultimodalDataset
from .metrics import classification_metrics, classwise_metrics, confusion, severity_metrics
from .model import build_model_from_config
from .plots import save_confusion_matrix, save_roc_curves
from .train import move_batch
from .utils import ensure_dir, get_device, save_json


@torch.no_grad()
def collect_predictions(model, loader, device):
    model.eval()
    y_true, y_pred, logits, sev_true, sev_pred = [], [], [], [], []
    for batch in loader:
        batch = move_batch(batch, device)
        out = model(batch["image"], batch["env"], batch["moderators"])
        lg = out["disease_logits"]
        pr = lg.argmax(dim=1)
        sv = out["severity_logits"].argmax(dim=1)
        logits.append(lg.detach().cpu().numpy())
        y_pred.extend(pr.detach().cpu().numpy().tolist())
        y_true.extend(batch["disease"].detach().cpu().numpy().tolist())
        sev_true.extend(batch["severity"].detach().cpu().numpy().tolist())
        sev_pred.extend(sv.detach().cpu().numpy().tolist())
    return {
        "y_true": np.asarray(y_true),
        "y_pred": np.asarray(y_pred),
        "logits": np.concatenate(logits, axis=0),
        "severity_true": np.asarray(sev_true),
        "severity_pred": np.asarray(sev_pred),
    }


def evaluate_checkpoint(checkpoint_path: str | Path, metadata: str | Path, image_root: str | Path, output_dir: str | Path, batch_size: int = 32, num_workers: int = 4) -> Dict:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config = checkpoint.get("config", {})
    config["metadata"] = str(metadata)
    config["image_root"] = str(image_root)
    device = get_device()
    dataset = AppleLeafMultimodalDataset(
        metadata_csv=metadata,
        image_root=image_root,
        image_size=int(config.get("model", {}).get("image_size", 224)),
        train=False,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    model = build_model_from_config(config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    pred = collect_predictions(model, loader, device)
    prob = softmax_np(pred["logits"])
    cls_metrics = classification_metrics(pred["y_true"], pred["y_pred"], prob)
    sev_metrics = severity_metrics(pred["severity_true"], pred["severity_pred"])
    cls_cm = confusion(pred["y_true"], pred["y_pred"], labels=list(range(len(DISEASE_CLASSES))))
    outdir = ensure_dir(output_dir)
    save_json({"classification": cls_metrics, "severity": sev_metrics}, outdir / "metrics.json")
    pd.DataFrame(classwise_metrics(pred["y_true"], pred["y_pred"], prob, DISEASE_CLASSES)).T.to_csv(outdir / "classwise_metrics.csv")
    pd.DataFrame(cls_cm, index=DISEASE_CLASSES, columns=DISEASE_CLASSES).to_csv(outdir / "confusion_matrix.csv")
    save_confusion_matrix(cls_cm, DISEASE_CLASSES, outdir / "confusion_matrix.png")
    try:
        save_roc_curves(pred["y_true"], prob, DISEASE_CLASSES, outdir / "roc_curves.png")
    except Exception:
        pass
    before = calibration_error(pred["y_true"], prob)
    logits_t = torch.tensor(pred["logits"], dtype=torch.float32)
    labels_t = torch.tensor(pred["y_true"], dtype=torch.long)
    scaler = TemperatureScaler()
    temp = scaler.fit(logits_t, labels_t)
    calibrated_prob = torch.softmax(scaler(logits_t), dim=1).detach().numpy()
    after = calibration_error(pred["y_true"], calibrated_prob)
    save_json({"temperature": temp, "before": before.__dict__, "after": after.__dict__}, outdir / "calibration.json")
    return {"classification": cls_metrics, "severity": sev_metrics, "calibration_before": before.__dict__, "calibration_after": after.__dict__}
