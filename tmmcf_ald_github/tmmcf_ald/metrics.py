"""Evaluation metrics for classification and severity prediction."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
)


def safe_auc(y_true: np.ndarray, y_prob: np.ndarray, multi_class: str = "ovr") -> float:
    try:
        return float(roc_auc_score(y_true, y_prob, multi_class=multi_class, average="macro"))
    except Exception:
        return float("nan")


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: Optional[np.ndarray] = None) -> Dict[str, float]:
    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
        "error_rate": float(1.0 - accuracy_score(y_true, y_pred)),
    }
    if y_prob is not None:
        result["macro_auc"] = safe_auc(y_true, y_prob)
    return result


def classwise_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: Optional[np.ndarray], labels: list[str]) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for idx, label in enumerate(labels):
        mask_true = y_true == idx
        pred_as = y_pred == idx
        tp = np.sum(mask_true & pred_as)
        fp = np.sum(~mask_true & pred_as)
        fn = np.sum(mask_true & ~pred_as)
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        auc = float("nan")
        if y_prob is not None:
            try:
                auc = float(roc_auc_score(mask_true.astype(int), y_prob[:, idx]))
            except Exception:
                pass
        out[label] = {"precision": precision, "recall": recall, "f1": f1, "auc": auc}
    return out


def severity_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    valid = y_true >= 0
    if valid.sum() == 0:
        return {"severity_accuracy": float("nan"), "macro_f1": float("nan"), "mae": float("nan"), "rmse": float("nan"), "qwk": float("nan")}
    yt = y_true[valid]
    yp = y_pred[valid]
    return {
        "severity_accuracy": float(accuracy_score(yt, yp)),
        "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0)),
        "mae": float(mean_absolute_error(yt, yp)),
        "rmse": float(np.sqrt(mean_squared_error(yt, yp))),
        "qwk": float(cohen_kappa_score(yt, yp, weights="quadratic")),
    }


def confusion(y_true: np.ndarray, y_pred: np.ndarray, labels: list[int] | None = None) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=labels)
