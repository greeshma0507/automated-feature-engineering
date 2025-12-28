from afe.preprocessing import load_data, preprocess_target, split_features_target
from afe.generators import generate_polynomial_features, generate_binned_features
from afe.featuretools_engine import generate_featuretools_features
from afe.scoring import score_features
from afe.selector import select_top_k_features

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

import pandas as pd
import numpy as np
import joblib
import os

# ================================
# 0. Create model directory
# ================================
os.makedirs("models", exist_ok=True)

# ================================
# 1. Load and preprocess data
# ================================
df = load_data("data/sample.csv")
df = preprocess_target(df)
X, y = split_features_target(df)

# ================================
# 2. Train-test split (NO leakage)
# ================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ================================
# 3. Feature generation (TRAIN ONLY)
# ================================
X_train_poly = generate_polynomial_features(X_train, degree=2)
X_train_binned = generate_binned_features(X_train, bins=5)
X_train_ft = generate_featuretools_features(X_train, y_train, max_depth=2)

X_train_combined = pd.concat(
    [X_train, X_train_poly, X_train_binned, X_train_ft],
    axis=1
)

# ================================
# 4. Feature scoring (TRAIN ONLY)
# ================================
feature_scores = score_features(X_train_combined, y_train)

# ================================
# 5. Select top-K features
# ================================
X_train_selected = select_top_k_features(
    X_train_combined,
    feature_scores,
    k=30
)

# ================================
# 6. Apply SAME transformations to TEST
# ================================
X_test_poly = generate_polynomial_features(X_test, degree=2)
X_test_binned = generate_binned_features(X_test, bins=5)
X_test_ft = generate_featuretools_features(X_test, None, max_depth=2)

X_test_combined = pd.concat(
    [X_test, X_test_poly, X_test_binned, X_test_ft],
    axis=1
)

X_test_selected = X_test_combined[X_train_selected.columns]

# ================================
# 7. Train final model
# ================================
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train_selected, y_train)

# ================================
# 🔥 SAVE TRAINED MODEL & FEATURES
# ================================
joblib.dump(model, "models/best_model.joblib")
joblib.dump(
    X_train_selected.columns.tolist(),
    "models/selected_features.pkl"
)

# ================================
# 8. Test-set evaluation
# ================================
y_test_pred = model.predict(X_test_selected)
y_test_proba = model.predict_proba(X_test_selected)[:, 1]

test_accuracy = accuracy_score(y_test, y_test_pred)
test_f1 = f1_score(y_test, y_test_pred)
test_roc_auc = roc_auc_score(y_test, y_test_proba)

# ================================
# 9. Cross-Validation (TRAIN ONLY)
# ================================
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

cv_accuracies = []
cv_f1_scores = []
cv_roc_auc_scores = []

for train_idx, val_idx in skf.split(X_train_selected, y_train):
    X_cv_train = X_train_selected.iloc[train_idx]
    X_cv_val = X_train_selected.iloc[val_idx]

    y_cv_train = y_train.iloc[train_idx]
    y_cv_val = y_train.iloc[val_idx]

    cv_model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    cv_model.fit(X_cv_train, y_cv_train)

    y_cv_pred = cv_model.predict(X_cv_val)
    y_cv_proba = cv_model.predict_proba(X_cv_val)[:, 1]

    cv_accuracies.append(accuracy_score(y_cv_val, y_cv_pred))
    cv_f1_scores.append(f1_score(y_cv_val, y_cv_pred))
    cv_roc_auc_scores.append(roc_auc_score(y_cv_val, y_cv_proba))

# ================================
# 🔥 SAVE METRICS
# ================================
metrics = {
    "test_accuracy": test_accuracy,
    "test_f1": test_f1,
    "test_roc_auc": test_roc_auc,
    "cv_accuracy_mean": float(np.mean(cv_accuracies)),
    "cv_f1_mean": float(np.mean(cv_f1_scores)),
    "cv_roc_auc_mean": float(np.mean(cv_roc_auc_scores)),
}

joblib.dump(metrics, "models/metrics.pkl")

# ================================
# 10. Results
# ================================
print("\nAutomated Feature Engineering Results (Professional Evaluation)")
print("----------------------------------------------------------------")
print(f"Selected feature count : {X_train_selected.shape[1]}")

print("\nTest Set Performance")
print(f"Accuracy : {test_accuracy:.4f}")
print(f"F1-score : {test_f1:.4f}")
print(f"ROC-AUC  : {test_roc_auc:.4f}")

print("\nCross-Validation (5-Fold, Train Set)")
print(f"Accuracy (mean) : {np.mean(cv_accuracies):.4f}")
print(f"F1-score (mean) : {np.mean(cv_f1_scores):.4f}")
print(f"ROC-AUC  (mean) : {np.mean(cv_roc_auc_scores):.4f}")

print("\nModel and metadata saved in /models directory")
