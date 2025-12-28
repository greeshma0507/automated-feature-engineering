# Automated Feature Engineering Engine

## Overview
This project implements an **Automated Feature Engineering Engine** for tabular datasets.  
The system automatically generates, scores, and selects the most relevant features, integrates seamlessly with scikit-learn pipelines, and evaluates performance across multiple datasets.

The project was developed as part of a **technical recruitment task** to demonstrate practical expertise in machine learning, feature engineering, and pipeline design.

---

## Key Features
- Automated feature generation:
  - Polynomial features
  - Numerical binning
  - Featuretools-based feature synthesis
- Feature scoring using **Mutual Information**
- Top-K feature selection
- Full integration with **scikit-learn Pipelines**
- Config-driven experimentation using YAML
- Support for **multiple datasets**
- Benchmarking of **Raw vs Engineered features**
- Reproducible results

---

## Technologies Used
- Python
- pandas
- scikit-learn
- Featuretools
- NumPy
- YAML (configuration management)

---

## Datasets
The following datasets were used, both sourced from the **UCI Machine Learning Repository** (via Kaggle):

1. **Breast Cancer Wisconsin (Diagnostic)**
   - Task: Binary classification
   - Domain: Medical diagnosis

2. **Wine Quality (Red Wine)**
   - Task: Binary classification (quality ≥ 6 vs < 6)
   - Domain: Food & chemical analysis

Using datasets from different domains demonstrates the **generality** of the feature engineering engine.

---

## Project Structure
```text
automated-feature-engineering/
├── afe/
│   ├── preprocessing.py
│   ├── generators.py
│   ├── scoring.py
│   ├── selector.py
│   ├── featuretools_engine.py
│   ├── auto_feature_engineer.py
│   ├── model_factory.py
│   └── config_loader.py
├── examples/
│   ├── train_baseline.py
│   ├── train_auto_select.py
│   └── train_multi_dataset.py
├── data/
│   ├── sample.csv
│   └── wine_quality.csv
├── config.yaml
├── benchmark_results.txt
└── README.md

How the System Works

Data Loading & Preprocessing

Dataset-specific target preprocessing

Safe handling of ID columns and missing values

Automated Feature Engineering

Polynomial expansion

Feature binning

Automated feature synthesis using Featuretools

Feature Scoring & Selection

Mutual Information used to rank features

Top-K features selected to avoid overfitting

Model Training

Raw baseline model (Logistic Regression)

AFE-enhanced model (Random Forest)

Evaluation

Accuracy

F1-score

ROC-AUC

Fair comparison using the same train-test split

Benchmark Results

| Dataset       | Pipeline | Accuracy   | F1-score   | ROC-AUC    |
| ------------- | -------- | ---------- | ---------- | ---------- |
| Breast Cancer | Raw      | 0.9737     | 0.9639     | 0.9960     |
| Breast Cancer | AFE      | **0.9737** | **0.9630** | **0.9987** |
| Wine Quality  | Raw      | 0.7406     | 0.7522     | 0.8242     |
| Wine Quality  | AFE      | **0.7937** | **0.8059** | **0.8883** |

Key Insight:
Feature engineering provides significant gains on complex, noisy datasets (Wine Quality), while gains saturate on simpler datasets with near-optimal baseline performance (Breast Cancer).

How to Run

Activate virtual environment:

venv\Scripts\activate


Run multi-dataset benchmark:

python -m examples.train_multi_dataset

Conclusion

This project demonstrates a production-style approach to automated feature engineering, emphasizing:

Generalization across datasets

Clean architecture

Fair benchmarking

Reproducibility

The results show that automated feature engineering is most beneficial when feature representation is a limiting factor, aligning with established machine learning principles.