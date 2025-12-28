def select_top_k_features(X, scores, k=30):
    top_features = scores.head(k).index
    X_selected = X[top_features]
    return X_selected
