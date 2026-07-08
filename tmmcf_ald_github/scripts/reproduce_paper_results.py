#!/usr/bin/env python
"""Create paper-reported tables and figures for TMMCF-ALD.

This script reproduces the result tables and plots from the numerical values reported
in the manuscript. It does not train the neural network.
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from tmmcf_ald.constants import DISEASE_CLASSES, SEVERITY_CLASSES
from tmmcf_ald.plots import save_bar_chart, save_calibration_plot, save_confusion_matrix, save_history_plot
from tmmcf_ald.report_values import PAPER_VALUES


def save_table(name: str, rows, table_dir: Path) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df.to_csv(table_dir / f"{name}.csv", index=False)
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs/paper_results")
    args = parser.parse_args()
    out = Path(args.output_dir)
    table_dir = out / "tables"
    fig_dir = out / "figures"
    table_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    save_table("overall_classification", PAPER_VALUES["overall_classification"], table_dir)
    classwise = save_table("classwise_performance", PAPER_VALUES["classwise"], table_dir)
    save_table("roc_auc", PAPER_VALUES["roc_auc"], table_dir)
    acc = save_table("training_validation_accuracy", PAPER_VALUES["accuracy_progression"], table_dir)
    loss = save_table("training_validation_loss", PAPER_VALUES["loss_progression"], table_dir)
    save_table("severity_performance", PAPER_VALUES["severity_performance"], table_dir)
    ablation = save_table("ablation_study", PAPER_VALUES["ablation"], table_dir)
    comparison = save_table("model_comparison", PAPER_VALUES["comparison"], table_dir)
    complexity = save_table("computational_complexity", PAPER_VALUES["complexity"], table_dir)
    calibration = save_table("calibration", PAPER_VALUES["calibration"], table_dir)
    attribution = save_table("causal_attribution", PAPER_VALUES["causal_attribution"], table_dir)
    mediator = save_table("mediator_contribution", PAPER_VALUES["mediator_contribution"], table_dir)
    moderator = save_table("moderator_significance", PAPER_VALUES["moderator_significance"], table_dir)

    cls_cm = np.asarray(PAPER_VALUES["classification_confusion"], dtype=int)
    pd.DataFrame(cls_cm, index=DISEASE_CLASSES, columns=DISEASE_CLASSES).to_csv(table_dir / "classification_confusion_matrix.csv")
    save_confusion_matrix(cls_cm, DISEASE_CLASSES, fig_dir / "figure_12_classification_confusion_matrix.png", title="TMMCF-ALD Classification Confusion Matrix")

    sev_cm = np.asarray(PAPER_VALUES["severity_confusion"], dtype=int)
    pd.DataFrame(sev_cm, index=SEVERITY_CLASSES, columns=SEVERITY_CLASSES).to_csv(table_dir / "severity_confusion_matrix.csv")
    save_confusion_matrix(sev_cm, SEVERITY_CLASSES, fig_dir / "figure_16_severity_confusion_matrix.png", title="TMMCF-ALD Severity Confusion Matrix")

    save_history_plot(acc.rename(columns={"Training Accuracy (%)": "training_accuracy", "Validation Accuracy (%)": "validation_accuracy"}), "Epoch", "training_accuracy", "validation_accuracy", "Accuracy (%)", fig_dir / "figure_14_accuracy_curve.png")
    save_history_plot(loss.rename(columns={"Training Loss": "training_loss", "Validation Loss": "validation_loss"}), "Epoch", "training_loss", "validation_loss", "Loss", fig_dir / "figure_15_loss_curve.png")
    save_bar_chart(ablation, "Model Variant", "Accuracy (%)", fig_dir / "figure_17_ablation_accuracy.png", title="Ablation Study", ylabel="Accuracy (%)")
    save_bar_chart(comparison, "Model", "Accuracy (%)", fig_dir / "figure_18_comparison_accuracy.png", title="Comparison with Deep Learning Models", ylabel="Accuracy (%)")
    save_bar_chart(complexity, "Model", "Inference Time (ms/image)", fig_dir / "figure_complexity_inference_time.png", title="Computational Complexity", ylabel="ms/image")
    before = calibration.iloc[0][["ECE", "MCE", "Brier Score"]].to_dict()
    after = calibration.iloc[1][["ECE", "MCE", "Brier Score"]].to_dict()
    save_calibration_plot(before, after, fig_dir / "figure_19_calibration_metrics.png")
    save_bar_chart(attribution, "Component", "Contribution (%)", fig_dir / "figure_20_causal_attribution.png", title="Causal Attribution Contribution", ylabel="Contribution (%)")
    save_bar_chart(mediator, "Symbol", "Contribution (%)", fig_dir / "mediator_contribution.png", title="Physiological Mediator Contribution", ylabel="Contribution (%)")
    save_bar_chart(moderator, "Moderator Variable", "Normalized Effect Score", fig_dir / "figure_21_moderator_effect_scores.png", title="Moderator Effect Analysis", ylabel="Normalized Effect Score")

    print(f"Saved paper-reported tables and figures to {out}")


if __name__ == "__main__":
    main()
