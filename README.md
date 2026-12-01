# ASBO Three-Class Prediction

A reproducible Python codebase for the manuscript:

> **A CT Radiomics and Deep Learning Model to Support Three Treatment Decisions in Adhesive Small Bowel Obstruction: A Retrospective Study with Case Illustration**

## Overview

This repository contains the complete analysis pipeline for developing and validating a multimodal machine-learning model that integrates **CT radiomics**, **deep-learning features**, and **clinical variables** to classify adhesive small bowel obstruction (ASBO) into three treatment pathways:

- **Class 0**: Conservative management  
- **Class 1**: Surgery without bowel resection  
- **Class 2**: Surgery with bowel resection

## Repository Structure

```
ASBO-ThreeClass-Prediction/
├── src/                          # Core analysis scripts
│   ├── run_pipeline.py           # Locked pipeline: ElasticNet FS + Multinomial LR
│   ├── screen_300.py             # 300-pipeline screening (15 FS × 20 classifiers)
│   ├── final_eval.py             # Full evaluation: ablation, DCA, bootstrap CIs
│   ├── compute_fig_data.py       # Compute data arrays for all figures
│   ├── train_cm.py               # Train model & compute confusion matrices
│   ├── plot_figs.py              # Standard-quality figure rendering
│   ├── plot_nature.py            # Nature-grade figure rendering (SVG/PDF/TIFF)
│   ├── plot_cm.py                # Confusion-matrix figure
│   ├── plot_radar.py             # Radar-chart figure (NRI / DCA metrics)
│   └── utils.py                  # Shared constants & helpers
├── figures/                      # Output directory for generated figures
├── data/                         # Data directory (see Data section below)
├── README.md
├── requirements.txt
└── .gitignore
```

## Quick Start

### 1. Environment

```bash
pip install -r requirements.txt
```

Requires Python 3.9+.

### 2. Data

Place the combined dataset as `data/00_combined.xlsx` with the following columns:

| Column | Description |
|--------|-------------|
| `dataset` | `train` / `tune` / `external` |
| `label` | 0 (conservative), 1 (surgery no resection), 2 (surgery with resection) |
| `年龄` | Age |
| `最高体温（℃）` | Max temperature |
| `WBC计数` | WBC count |
| `血小板` | Platelets |
| `Hb` | Hemoglobin |
| `中性粒细胞数` | Neutrophils |
| `淋巴细胞数` | Lymphocytes |
| `C反应蛋白` | CRP |
| `降钙素原` | Procalcitonin |
| `Na+` | Sodium |
| `K+` | Potassium |
| `Ca2+` | Calcium |
| `Cl-` | Chloride |
| `葡萄糖` | Glucose |
| `凝血酶时间` | Thrombin time |
| `凝血酶原时间` | Prothrombin time |
| `部分凝血活酶时间` | APTT |
| `纤维蛋白原` | Fibrinogen |
| `性别编码` | Sex (encoded) |
| `rad_score` | Radiomics score (continuous) |
| `dl_score` | Deep-learning score (continuous) |

### 3. Run the Pipeline

```bash
cd src

# Step 1: Screen 300 ML pipelines
python screen_300.py

# Step 2: Run the locked final pipeline
python run_pipeline.py

# Step 3: Full evaluation (ablation, DCA, bootstrap CIs)
python final_eval.py

# Step 4: Compute figure data
python compute_fig_data.py

# Step 5: Generate confusion matrices
python train_cm.py

# Step 6: Generate all figures
python plot_nature.py      # Nature-grade figures
python plot_figs.py        # Standard figures
python plot_cm.py          # Confusion matrix
python plot_radar.py       # Radar chart
```

## Methodology Summary

| Component | Details |
|-----------|---------|
| **Feature extraction** | 963D handcrafted radiomics (PyRadiomics, IBSI) + 2,048D DL features (ResNet50, RadImageNet) |
| **Feature selection** | ElasticNet (saga, l1_ratio=0.5) with 5-fold CV |
| **Classifier** | Multinomial logistic regression |
| **Imbalance handling** | SMOTE within training folds only |
| **Validation** | Independent external validation (n=841) |
| **Screening** | 300 pipelines = 15 feature-selection methods × 20 classifiers |

## Key Results (External Validation)

| Metric | Value |
|--------|-------|
| Macro-average AUC | 0.910 (95% CI: 0.893–0.927) |
| Class 0 AUC | 0.915 |
| Class 1 AUC | 0.819 |
| Class 2 AUC | 0.997 |
| Sensitivity (Class 0/1/2) | 75.0% / 69.6% / 95.8% |
| Specificity (Class 0/1/2) | 87.6% / 78.5% / 99.0% |
| Brier score (Class 0/1/2) | 0.113 / 0.119 / 0.015 |

## Citation

If you use this code, please cite the corresponding manuscript.

## License

MIT License
