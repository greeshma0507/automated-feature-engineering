import os
import joblib
import numpy as np
from datetime import datetime

from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from afe.preprocessing import load_data, preprocess_target, split_features_target
from afe.auto_feature_engineer import AutomatedFeatureEngineer
from afe.config_loader import load_config
from afe.model_factory import get_model
from afe.experiment_logger import ExperimentLogger

# ================================
# 1. Load config & experiment logger
# ================================
config = load_config("config.yaml")
logger = ExperimentLogger()

os.makedirs("models", exist_ok=True)

# ================================
# 2. Load and preprocess data
# ================================
df = load_data(config["data"]["path"])
df = preprocess_target(df)
X, y = split_features_target(df)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=config["evaluation"]["test_size"],
    stratify=y,
    random_state=config["evaluation"]["random_state"],
)

# ================================
# 3. Feature engineering component
# ================================
feature_engineer = AutomatedFeatureEngineer(
    polynomial_degree=config["feature_engineering"]["polynomial_degree"],
    binning_bins=config["feature_engineering"]["binning_bins"],
    featuretools_max_depth=config["feature_engineering"]["featuretools_max_depth"],
    top_k_features=config["feature_engineering"]["top_k_features"],
)

# ================================
# 4. Train, evaluate & compare models
# ================================
best_pipeline = None
best_score = -1
best_model_name = None

results = {}

for model_cfg in config["models"]:
    model_name = model_cfg["name"]
    model = get_model(
        model_cfg,
        random_state=config["evaluation"]["random_state"]
    )

    pipeline = Pipeline(
        steps=[
            ("features", feature_engineer),
            ("model", model),
        ]
    )

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }

    results[model_name] = metrics

    # Log experiment
    logger.log(
        config=config,
        model_name=model_name,
        metrics=metrics
    )

    # Select best model (ROC-AUC)
    if metrics["roc_auc"] > best_score:
        best_score = metrics["roc_auc"]
        best_pipeline = pipeline
        best_model_name = model_name

# ================================
# 5. Save best model (versioned)
# ================================
version = datetime.utcnow().strftime("%Y%m%d_%H%M%S")

best_model_path = f"models/best_pipeline_{best_model_name}_{version}.joblib"

joblib.dump(best_pipeline, best_model_path)
joblib.dump(results, "models/model_comparison.pkl")

# ================================
# 6. Print results
# ================================
print("\nModel Comparison Results")
print("------------------------")

for name, m in results.items():
    print(
        f"{name:<20} | "
        f"Acc: {m['accuracy']:.4f}, "
        f"F1: {m['f1_score']:.4f}, "
        f"AUC: {m['roc_auc']:.4f}"
    )

print("\nBest Model Selected")
print("-------------------")
print(f"Model   : {best_model_name}")
print(f"ROC-AUC : {best_score:.4f}")
print(f"Saved as: {best_model_path}")

print("\nExperiment details logged in: experiments/experiments.json")
