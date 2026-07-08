"""Plotting utilities."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, roc_curve, auc


def save_history_plot(history: pd.DataFrame, x: str, y1: str, y2: str, ylabel: str, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 5))
    plt.plot(history[x], history[y1], label=y1.replace("_", " ").title())
    plt.plot(history[x], history[y2], label=y2.replace("_", " ").title())
    plt.xlabel(x.title())
    plt.ylabel(ylabel)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def save_confusion_matrix(cm: np.ndarray, labels: List[str], path: str | Path, title: str = "Confusion Matrix") -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title(title)
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close(fig)


def save_bar_chart(df: pd.DataFrame, x: str, y: str, path: str | Path, title: str = "", ylabel: str | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(9, 5))
    plt.bar(df[x].astype(str), df[y])
    plt.xticks(rotation=35, ha="right")
    plt.ylabel(ylabel or y)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def save_roc_curves(y_true: np.ndarray, y_prob: np.ndarray, labels: List[str], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 6))
    for i, label in enumerate(labels):
        binary = (y_true == i).astype(int)
        fpr, tpr, _ = roc_curve(binary, y_prob[:, i])
        plt.plot(fpr, tpr, label=f"{label} (AUC={auc(fpr, tpr):.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", label="Chance")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def save_calibration_plot(before: Dict[str, float], after: Dict[str, float], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    labels = ["ECE", "MCE", "Brier Score"]
    before_values = [before["ECE"], before["MCE"], before["Brier Score"]]
    after_values = [after["ECE"], after["MCE"], after["Brier Score"]]
    x = np.arange(len(labels))
    width = 0.35
    plt.figure(figsize=(7, 5))
    plt.bar(x - width / 2, before_values, width, label="Before")
    plt.bar(x + width / 2, after_values, width, label="After")
    plt.xticks(x, labels)
    plt.ylabel("Error")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()
