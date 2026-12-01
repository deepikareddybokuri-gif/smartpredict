"""
predict.py - use the saved model to score one machine reading.

Example:
    from src.predict import predict_failure
    predict_failure({"Type": "L", "Air temperature [K]": 300.1,
                     "Process temperature [K]": 310.0, "Rotational speed [rpm]": 1300,
                     "Torque [Nm]": 62.0, "Tool wear [min]": 210})
"""

from functools import lru_cache

import joblib
import pandas as pd

from src.features import feature_matrix
from src.train import MODEL_PATH, train


@lru_cache(maxsize=1)
def load_model() -> dict:
    if not MODEL_PATH.exists():   # first run: train and save a model
        train()
    return joblib.load(MODEL_PATH)


def risk_level(probability: float, threshold: float = 0.5) -> str:
    if probability >= threshold:
        return "HIGH - schedule maintenance now"
    if probability >= threshold / 2:
        return "MEDIUM - inspect soon"
    return "LOW - normal operation"


def predict_failure(reading: dict) -> dict:
    bundle = load_model()
    X = feature_matrix(pd.DataFrame([reading]))[bundle["features"]]
    probability = float(bundle["model"].predict_proba(X)[0, 1])
    threshold = bundle.get("threshold", 0.5)
    return {"failure_probability": round(probability, 3), "risk": risk_level(probability, threshold)}
