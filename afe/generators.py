import pandas as pd
from sklearn.preprocessing import PolynomialFeatures

# ================================
# Polynomial Feature Generator
# ================================
def generate_polynomial_features(X, degree=2):
    """
    Generates polynomial features while preserving index alignment.
    """

    X_clean = X.fillna(0)

    poly = PolynomialFeatures(
        degree=degree,
        include_bias=False
    )

    X_poly = poly.fit_transform(X_clean)
    feature_names = poly.get_feature_names_out(X.columns)

    # 🔥 FIX: Preserve original index
    X_poly_df = pd.DataFrame(
        X_poly,
        columns=feature_names,
        index=X.index
    )

    return X_poly_df


# ================================
# Binning Feature Generator
# ================================
def generate_binned_features(X, bins=5):
    """
    Generates binned features while preserving index alignment.
    """

    X_binned = pd.DataFrame(index=X.index)

    for column in X.columns:
        X_binned[column + "_binned"] = pd.cut(
            X[column],
            bins=bins,
            labels=False
        )

    X_binned = X_binned.fillna(-1)

    return X_binned
