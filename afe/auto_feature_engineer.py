import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from afe.generators import generate_polynomial_features, generate_binned_features
from afe.featuretools_engine import generate_featuretools_features
from afe.scoring import score_features
from afe.selector import select_top_k_features

class AutomatedFeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        polynomial_degree=2,
        binning_bins=5,
        featuretools_max_depth=1,
        top_k_features=30
    ):
        self.polynomial_degree = polynomial_degree
        self.binning_bins = binning_bins
        self.featuretools_max_depth = featuretools_max_depth
        self.top_k_features = top_k_features
        self.selected_features_ = None

    def fit(self, X, y):
        # Generate features
        X_poly = generate_polynomial_features(X, self.polynomial_degree)
        X_binned = generate_binned_features(X, self.binning_bins)
        X_ft = generate_featuretools_features(
            X, y, self.featuretools_max_depth
        )

        X_combined = pd.concat([X, X_poly, X_binned, X_ft], axis=1)

        # Score & select features
        scores = score_features(X_combined, y)
        X_selected = select_top_k_features(
            X_combined, scores, self.top_k_features
        )

        self.selected_features_ = X_selected.columns
        return self

    def transform(self, X):
        X_poly = generate_polynomial_features(X, self.polynomial_degree)
        X_binned = generate_binned_features(X, self.binning_bins)
        X_ft = generate_featuretools_features(
            X, None, self.featuretools_max_depth
        )

        X_combined = pd.concat([X, X_poly, X_binned, X_ft], axis=1)
        return X_combined[self.selected_features_]
