from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

def get_model(model_config, random_state=42):
    name = model_config["name"]

    if name == "logistic_regression":
        return LogisticRegression(
            max_iter=1000,
            solver="liblinear",
            random_state=random_state
        )

    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=model_config.get("n_estimators", 100),
            random_state=random_state,
            n_jobs=-1
        )

    if name == "gradient_boosting":
        return GradientBoostingClassifier(
            random_state=random_state
        )

    raise ValueError(f"Unknown model type: {name}")
