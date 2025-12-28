import featuretools as ft
import pandas as pd

def generate_featuretools_features(X, y=None, max_depth=1):
    """
    Generates automated features using Featuretools (Deep Feature Synthesis)
    with correct index alignment for safe concatenation.
    """

    # ================================
    # 1. Preserve original index
    # ================================
    original_index = X.index

    # ================================
    # 2. Prepare dataframe for Featuretools
    # Featuretools resets index internally
    # ================================
    df = X.copy()

    if y is not None:
        df["target"] = y.values

    # Reset index so Featuretools can create its own index safely
    df = df.reset_index(drop=True)

    # ================================
    # 3. Create EntitySet
    # ================================
    es = ft.EntitySet(id="dataset")

    es = es.add_dataframe(
        dataframe_name="data",
        dataframe=df,
        index="ft_index",
        make_index=True
    )

    # ================================
    # 4. Run Deep Feature Synthesis
    # ================================
    feature_matrix, _ = ft.dfs(
        entityset=es,
        target_dataframe_name="data",
        max_depth=max_depth,
        verbose=False
    )

    # ================================
    # 5. Drop target leakage
    # ================================
    if "target" in feature_matrix.columns:
        feature_matrix = feature_matrix.drop(columns=["target"])

    # ================================
    # 6. NaN safety
    # ================================
    feature_matrix = feature_matrix.fillna(0)

    # ================================
    # 7. 🔥 CRITICAL FIX:
    # Restore original index to prevent row mismatch
    # ================================
    feature_matrix.index = original_index

    return feature_matrix
