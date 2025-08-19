# train_model.py
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
from datetime import datetime
import os

# -------------------------
# Configuration
# -------------------------
RANDOM_STATE = 42
N_SAMPLES = 5000
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.pkl")

print("Model will be saved to:", MODEL_PATH)

# -------------------------
# 1) Create synthetic dataset
# -------------------------
rng = np.random.default_rng(RANDOM_STATE)
sqft = rng.integers(500, 3500, size=N_SAMPLES)
bedrooms = rng.integers(1, 6, size=N_SAMPLES)
bathrooms = rng.integers(1, 5, size=N_SAMPLES)
age = rng.integers(0, 60, size=N_SAMPLES)

# Pricing formula + noise
price = 50000 + 180*sqft + 20000*bedrooms + 25000*bathrooms - 1200*age + rng.normal(0, 30000, N_SAMPLES)

df = pd.DataFrame({
    "sqft": sqft,
    "bedrooms": bedrooms,
    "bathrooms": bathrooms,
    "age": age,
    "price": price
})

X = df[["sqft", "bedrooms", "bathrooms", "age"]]
y = df["price"]

# -------------------------
# 2) Train/test split
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)

# -------------------------
# 3) Build pipeline
# -------------------------
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

# Train the model
pipeline.fit(X_train, y_train)

# -------------------------
# 4) Evaluate
# -------------------------
y_pred = pipeline.predict(X_test)
metrics = {
    "MAE": float(mean_absolute_error(y_test, y_pred)),
    "RMSE": float(np.sqrt(mean_squared_error(y_test, y_pred))),  # works in all sklearn versions
    "R2": float(r2_score(y_test, y_pred)),
    "residual_std": float(np.std(y_test - y_pred))
}

# -------------------------
# 5) Save model + metadata
# -------------------------
artifact = {
    "pipeline": pipeline,
    "feature_names": ["sqft", "bedrooms", "bathrooms", "age"],
    "problem_type": "regression",
    "model_type": "LinearRegression",
    "trained_at": datetime.utcnow().isoformat() + "Z",
    "metrics": metrics
}

joblib.dump(artifact, MODEL_PATH)
print("Saved model to:", MODEL_PATH)
print("Test metrics:", metrics)
