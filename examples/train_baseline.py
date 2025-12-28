from afe.preprocessing import load_data, preprocess_target, split_features_target
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# ================================
# 1. Load dataset
# ================================
df = load_data("data/sample.csv")

# ================================
# 2. Convert target (M/B → 1/0)
# ================================
df = preprocess_target(df)

# ================================
# 3. Split features and target
# ================================
X, y = split_features_target(df)

# ================================
# 4. Train-test split
# ================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ================================
# 5. Initialize baseline model
# ================================
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# ================================
# 6. Train model
# ================================
model.fit(X_train, y_train)

# ================================
# 7. Make predictions
# ================================
y_pred = model.predict(X_test)

# ================================
# 8. Evaluate performance
# ================================
accuracy = accuracy_score(y_test, y_pred)

print("Baseline Model Results")
print("----------------------")
print("Dataset shape :", df.shape)
print("Train shape   :", X_train.shape)
print("Test shape    :", X_test.shape)
print("Baseline Accuracy:", accuracy)
