"""
FactoryGuard AI – Week 1 Feature Engineering
"""

import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import joblib

# Load dataset
df = pd.read_csv("sensor_data.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df.sort_values(["machine_id", "timestamp"])

sensors = ["vibration", "temperature", "pressure"]

# Rolling statistics
for w in [1, 6, 12]:
    for s in sensors:
        df[f"{s}_mean_{w}h"] = df.groupby("machine_id")[s].rolling(w, 1).mean().reset_index(0, drop=True)
        df[f"{s}_std_{w}h"] = df.groupby("machine_id")[s].rolling(w, 1).std().reset_index(0, drop=True)

# Lag features
for lag in [1, 2, 6, 12, 24]:
    for s in sensors:
        df[f"{s}_lag_{lag}h"] = df.groupby("machine_id")[s].shift(lag)

# Exponential Moving Averages
for span in [3, 6, 12]:
    for s in sensors:
        df[f"{s}_ema_{span}h"] = df.groupby("machine_id")[s].transform(
            lambda x: x.ewm(span=span, adjust=False).mean()
        )

# Statistical features
for s in sensors:
    df[f"{s}_min_6h"] = df.groupby("machine_id")[s].rolling(6, 1).min().reset_index(0, drop=True)
    df[f"{s}_max_6h"] = df.groupby("machine_id")[s].rolling(6, 1).max().reset_index(0, drop=True)
    df[f"{s}_var_12h"] = df.groupby("machine_id")[s].rolling(12, 1).var().reset_index(0, drop=True)

# Handle missing values
df = df.fillna(method="bfill").fillna(method="ffill")

# Feature list
features = [c for c in df.columns if c not in ["timestamp", "machine_id", "failure"]]

# Pipeline
pipeline = Pipeline([
    ("scaler", StandardScaler())
])

pipeline.fit(df[features])

# Save outputs
joblib.dump(pipeline, "feature_pipeline.pkl")
joblib.dump({"features": features}, "feature_names.pkl")
df.to_csv("engineered_features.csv", index=False)

print("Week-1 feature engineering completed")
