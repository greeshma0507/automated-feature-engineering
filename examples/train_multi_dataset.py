import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from afe.preprocessing import load_data, preprocess_target, split_features_target
from afe.auto_feature_engineer import AutomatedFeatureEngineer
from afe.config_loader import load_config
from afe.model_factory import get_model

# ================================
# Load config
# ================================
config = load_config("config.yaml")

benchmark_results = {}

# ================================
# Loop through datasets
# ================================
for dataset in config["datasets"]:
    name = dataset["name"]
    path = dataset["path"]
    target_column = dataset["target_column"]

    print(f"\nRunning dataset: {name}")
    print("-" * 45)

    # Load & preprocess
    df = load_data(path)
    df = preprocess_target(df, dataset_name=name)
    X, y = split_features_target(df, target_column)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config["evaluation"]["test_size"],
        stratify=y,
        random_state=config["evaluation"]["random_state"],
    )

    # =====================================================
    # 1️⃣ RAW FEATURE PIPELINE (Weak Baseline)
    # Logistic Regression + Scaling
    # =====================================================
    raw_model = get_model(
        {"name": "logistic_regression"},
        random_state=config["evaluation"]["random_state"],
    )

    raw_pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("model", raw_model),
        ]
    )

    raw_pipeline.fit(X_train, y_train)

    y_raw_pred = raw_pipeline.predict(X_test)
    y_raw_proba = raw_pipeline.predict_proba(X_test)[:, 1]

    raw_metrics = {
        "accuracy": accuracy_score(y_test, y_raw_pred),
        "f1": f1_score(y_test, y_raw_pred),
        "roc_auc": roc_auc_score(y_test, y_raw_proba),
    }

    # =====================================================
    # 2️⃣ AFE PIPELINE (Strong Model + Feature Engineering)
    # =====================================================
    afe_model = get_model(
        {"name": "random_forest"},
        random_state=config["evaluation"]["random_state"],
    )

    afe_pipeline = Pipeline(
        steps=[
            (
                "features",
                AutomatedFeatureEngineer(
                    polynomial_degree=config["feature_engineering"]["polynomial_degree"],
                    binning_bins=config["feature_engineering"]["binning_bins"],
                    featuretools_max_depth=config["feature_engineering"]["featuretools_max_depth"],
                    top_k_features=config["feature_engineering"]["top_k_features"],
                ),
            ),
            ("model", afe_model),
        ]
    )

    afe_pipeline.fit(X_train, y_train)

    y_afe_pred = afe_pipeline.predict(X_test)
    y_afe_proba = afe_pipeline.predict_proba(X_test)[:, 1]

    afe_metrics = {
        "accuracy": accuracy_score(y_test, y_afe_pred),
        "f1": f1_score(y_test, y_afe_pred),
        "roc_auc": roc_auc_score(y_test, y_afe_proba),
    }

    # ================================
    # Store results
    # ================================
    benchmark_results[name] = {
        "raw": raw_metrics,
        "afe": afe_metrics,
    }

# ================================
# Print Benchmark Summary
# ================================
print("\nRAW vs AFE BENCHMARK RESULTS")
print("=" * 60)

for dataset, results in benchmark_results.items():
    print(f"\nDataset: {dataset}")
    print("-" * 60)

    print(
        f"RAW  | "
        f"Acc: {results['raw']['accuracy']:.4f} | "
        f"F1: {results['raw']['f1']:.4f} | "
        f"AUC: {results['raw']['roc_auc']:.4f}"
    )

    print(
        f"AFE  | "
        f"Acc: {results['afe']['accuracy']:.4f} | "
        f"F1: {results['afe']['f1']:.4f} | "
        f"AUC: {results['afe']['roc_auc']:.4f}"
    )
