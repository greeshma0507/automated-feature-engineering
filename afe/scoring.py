import pandas as pd
from sklearn.feature_selection import mutual_info_classif

def score_features(X, y):
    """
    Scores features using Mutual Information.
    Ensures no NaN values are passed to the scorer.
    """

    # 🔥 CRITICAL SAFETY STEP
    X_clean = X.fillna(0)

    scores = mutual_info_classif(
        X_clean,
        y,
        random_state=42
    )

    scores_series = pd.Series(scores, index=X.columns)
    scores_series = scores_series.sort_values(ascending=False)

    return scores_series
