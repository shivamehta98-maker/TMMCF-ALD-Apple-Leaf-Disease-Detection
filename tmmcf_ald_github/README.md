# TMMCF-ALD: Temporal Mediator–Moderator Causal Framework for Apple Leaf Disease Detection

This repository contains an original PyTorch implementation of the **TMMCF-ALD** framework described in the manuscript:

**TMMCF-ALD: A Temporal Mediator–Moderator Causal Framework with Swin Transformer and Explainable Artificial Intelligence for Apple Leaf Disease Detection**

The code is designed for GitHub upload and can be executed without editing Python files. Dataset paths and hyperparameters are controlled through `configs/tmmcf_ald.yaml` or command-line arguments.

## Paper-reported performance

The manuscript reports the following main results:

| Task | Metric | Value |
|---|---:|---:|
| Disease classification | Accuracy | 98.61% |
| Disease classification | Macro F1-score | 98.60% |
| Disease classification | Macro AUC | 0.996 |
| Disease classification | MCC | 0.981 |
| Disease classification | Cohen's Kappa | 0.981 |
| Severity prediction | Accuracy | 96.84% |
| Severity prediction | MAE | 0.038 |
| Severity prediction | RMSE | 0.129 |
| Severity prediction | QWK | 0.968 |

`python scripts/reproduce_paper_results.py` creates CSV tables and result plots that match the reported manuscript values. The training code computes real results from the dataset supplied by the user.

## Important reproducibility note

The manuscript provides the architecture, hyperparameters, class counts, confusion matrices, and reported metrics, but it does **not** include the actual image files, severity labels, fourteen-day environmental time-series values, moderator metadata, or exact fold assignment file. Therefore, exact retraining values can only be reproduced when the same data, same auxiliary metadata, and same folds are used.

This repository includes:

1. full PyTorch model code for the Swin + GRU + mediator + moderator-aware causal attention framework;
2. training, validation, five-fold cross-validation, evaluation, calibration, plotting, and explainability utilities;
3. a metadata builder for ImageFolder-style apple leaf datasets;
4. a paper-results reproduction script for the exact reported tables and figures;
5. a smoke-test demo that runs with generated synthetic data.

## Folder structure expected for real training

A folder-style dataset may look like this:

```text
datasets/apple_leaf/
  Healthy/
    img001.jpg
    img002.jpg
  Apple Scab/
    img101.jpg
  Cedar Apple Rust/
    img201.jpg
  Black Rot/
    img301.jpg
```

The manuscript cites the Apple Leaf Disease dataset from Kaggle. After downloading it, place the extracted images under a dataset folder and build metadata:

```bash
python scripts/build_metadata.py \
  --image-root datasets/apple_leaf \
  --output data/metadata.csv
```

For complete TMMCF-ALD training, the metadata CSV can also include severity, 14-day environmental variables, and moderator variables. A template is provided at `data/metadata_template.csv`.

## Metadata format

Required columns:

```text
image_path,disease_label
```

Optional columns for full multimodal training:

```text
severity_label,
T_1,...,T_14,
RH_1,...,RH_14,
RF_1,...,RF_14,
LW_1,...,LW_14,
SM_1,...,SM_14,
SR_1,...,SR_14,
WS_1,...,WS_14,
apple_cultivar,leaf_age,season,orchard_location,irrigation_strategy,pesticide_treatment_history,image_acquisition_conditions
```

Disease labels can be either text labels or numeric IDs:

```text
0 = Healthy
1 = Apple Scab
2 = Cedar Apple Rust
3 = Black Rot
```

Severity labels can be either text labels or numeric IDs:

```text
0 = Mild
1 = Moderate
2 = Severe
```

When optional auxiliary columns are absent, the code uses zero placeholders so the pipeline remains runnable. For valid paper-level scientific claims, real environmental, severity, and moderator metadata should be provided.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproduce paper tables and figures

```bash
python scripts/reproduce_paper_results.py --output-dir outputs/paper_results
```

This creates:

```text
outputs/paper_results/tables/*.csv
outputs/paper_results/figures/*.png
```

## Run a quick smoke test

This generates a small synthetic dataset and runs a one-epoch test of the full training pipeline using the lightweight visual encoder.

```bash
python scripts/run_demo.py --work-dir outputs/demo --epochs 1
```

## Train on the real dataset

After building `data/metadata.csv`, run:

```bash
python scripts/train.py \
  --config configs/tmmcf_ald.yaml \
  --metadata data/metadata.csv \
  --image-root datasets/apple_leaf \
  --output-dir outputs/tmmcf_ald_run
```

To reduce GPU memory requirements, set `visual_backbone: tiny_cnn` in the YAML or pass:

```bash
python scripts/train.py --visual-backbone tiny_cnn --epochs 5
```

For manuscript-style training, the default configuration uses:

- image size: 224 × 224
- batch size: 32
- learning rate: 0.0001
- optimizer: AdamW
- GRU hidden units: 128
- dropout: 0.3
- epochs: 100
- cross-validation: 5 folds

## Evaluate a saved checkpoint

```bash
python scripts/evaluate.py \
  --checkpoint outputs/tmmcf_ald_run/fold_1/best_model.pt \
  --metadata data/metadata.csv \
  --image-root datasets/apple_leaf \
  --output-dir outputs/evaluation
```

## Predict one image

```bash
python scripts/predict.py \
  --checkpoint outputs/tmmcf_ald_run/fold_1/best_model.pt \
  --image path/to/apple_leaf.jpg
```

## License

This code is provided for academic research and reproducibility support.
