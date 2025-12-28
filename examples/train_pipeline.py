import os
import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from afe.preprocessing import load_data, preprocess_target, split_features_target
from afe.auto_feature_engineer import AutomatedFeatureEngineer
from afe.config_loader import load_config

# ================================
# 1. Load configuration
# ================================
config = load_config("config.yaml")

# ================================
# 2. Create output directory
# ================================
os.makedirs("models", exist_ok=True)

# ================================
# 3. Load & preprocess data
# ================================
df = load_data(config["data"]["path"])
df = preprocess_target(df)
X, y = split_features_target(df)

# ================================
# 4. Train-test split
# ================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=config["evaluation"]["test_size"],
    random_state=config["model"]["random_state"],
    stratify=y
)

# ================================
# 5. Build sklearn Pipeline
# ================================
pipeline = Pipeline(
    steps=[
        (
            "feature_engineering",
            AutomatedFeatureEngineer(
                polynomial_degree=config["feature_engineering"]["polynomial_degree"],
                binning_bins=config["feature_engineering"]["binning_bins"],
                featuretools_max_depth=config["feature_engineering"]["featuretools_max_depth"],
                top_k_features=config["feature_engineering"]["top_k_features"],
            ),
        ),
        (
            "model",
            RandomForestClassifier(
                n_estimators=config["model"]["n_estimators"],
                random_state=config["model"]["random_state"],
                n_jobs=-1,
            ),
        ),
    ]
)

# ================================
# 6. Train pipeline
# ================================
pipeline.fit(X_train, y_train)

# ================================
# 7. Test-set evaluation
# ================================
y_test_pred = pipeline.predict(X_test)
y_test_proba = pipeline.predict_proba(X_test)[:, 1]

test_accuracy = accuracy_score(y_test, y_test_pred)
test_f1 = f1_score(y_test, y_test_pred)
test_roc_auc = roc_auc_score(y_test, y_test_proba)

# ================================
# 8. Cross-validation (TRAIN ONLY)
# ================================
skf = StratifiedKFold(
    n_splits=config["evaluation"]["cv_folds"],
    shuffle=True,
    random_state=config["model"]["random_state"],
)

cv_acc, cv_f1, cv_auc = [], [], []

for train_idx, val_idx in skf.split(X_train, y_train):
    X_cv_train = X_train.iloc[train_idx]
    X_cv_val = X_train.iloc[val_idx]
    y_cv_train = y_train.iloc[train_idx]
    y_cv_val = y_train.iloc[val_idx]

    pipeline.fit(X_cv_train, y_cv_train)

    y_cv_pred = pipeline.predict(X_cv_val)
    y_cv_proba = pipeline.predict_proba(X_cv_val)[:, 1]

    cv_acc.append(accuracy_score(y_cv_val, y_cv_pred))
    cv_f1.append(f1_score(y_cv_val, y_cv_pred))
    cv_auc.append(roc_auc_score(y_cv_val, y_cv_proba))

# ================================
# 9. Save model & metrics
# ================================
metrics = {
    "test_accuracy": test_accuracy,
    "test_f1": test_f1,
    "test_roc_auc": test_roc_auc,
    "cv_accuracy_mean": float(np.mean(cv_acc)),
    "cv_f1_mean": float(np.mean(cv_f1)),
    "cv_roc_auc_mean": float(np.mean(cv_auc)),
}

joblib.dump(pipeline, "models/afe_pipeline.joblib")
joblib.dump(metrics, "models/metrics_pipeline.pkl")

# ================================
# 10. Results
# ================================
print("\nAutomated Feature Engineering Pipeline (Config-Driven)")
print("------------------------------------------------------")
print(f"Test Accuracy : {test_accuracy:.4f}")
print(f"Test F1-score : {test_f1:.4f}")
print(f"Test ROC-AUC  : {test_roc_auc:.4f}")

print("\nCross-Validation Results")
print(f"Accuracy (mean): {np.mean(cv_acc):.4f}")
print(f"F1-score (mean): {np.mean(cv_f1):.4f}")
print(f"ROC-AUC (mean) : {np.mean(cv_auc):.4f}")

print("\nPipeline and metrics saved in /models")
