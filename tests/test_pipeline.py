"""Tests for data, features, training and prediction. Run: python -m pytest"""

from src.data import FAILURE_MODES, TARGET, generate_synthetic
from src.features import ENGINEERED, feature_matrix
from src.train import train


def test_synthetic_data_shape_and_failure_rate():
    df = generate_synthetic(n=5000)
    assert len(df) == 5000
    assert set(FAILURE_MODES + [TARGET]).issubset(df.columns)
    assert 0.01 < df[TARGET].mean() < 0.10   # failures are rare, like real factories


def test_engineered_features():
    X = feature_matrix(generate_synthetic(n=100))
    for col in ENGINEERED:
        assert col in X.columns
    assert X.isna().sum().sum() == 0
    assert (X["temp_diff"] > 0).all()


def test_model_learns_failures():
    result = train(generate_synthetic(n=5000, seed=1), save=False)
    best = result["results"][result["best_model"]]
    assert best["roc_auc"] > 0.9
    assert best["recall"] > 0.7


def test_predict_returns_probability():
    from src.predict import predict_failure

    risky = predict_failure({"Type": "L", "Air temperature [K]": 302.0,
                             "Process temperature [K]": 310.0, "Rotational speed [rpm]": 1250,
                             "Torque [Nm]": 70.0, "Tool wear [min]": 230})
    safe = predict_failure({"Type": "H", "Air temperature [K]": 298.0,
                            "Process temperature [K]": 309.0, "Rotational speed [rpm]": 1500,
                            "Torque [Nm]": 40.0, "Tool wear [min]": 20})
    assert 0.0 <= safe["failure_probability"] <= 1.0
    assert risky["failure_probability"] > safe["failure_probability"]
