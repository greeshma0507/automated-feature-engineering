import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from .generators import generate_polynomial_features, generate_binned_features

class AutomatedFeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self, degree=2, bins=5):
        self.degree = degree
        self.bins = bins

    def fit(self, X, y=None):
        # No learning needed for feature generation
        return self

    def transform(self, X):
        X_poly = generate_polynomial_features(X, self.degree)
        X_binned = generate_binned_features(X, self.bins)

        X_combined = pd.concat([X, X_poly, X_binned], axis=1)
        return X_combined
