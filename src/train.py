"""
train.py - train and compare models, then save the best one.

Run:  python -m src.train

Steps
1. Load data and build features
2. Stratified train/test split (failures are rare: ~3% of rows)
3. Compare a Logistic Regression baseline with Random Forest and Gradient Boosting
4. Tune the decision threshold on a validation split: missing a failure is
   more expensive than a false alarm, so 0.5 is rarely the best cut-off
5. Evaluate on the untouched test set with metrics that matter for rare
   failures: recall, precision, F1 and ROC-AUC (accuracy alone is misleading:
   predicting "no failure" every time already gives ~96% accuracy)
6. Save the best model, metrics and charts to models/ and reports/
"""

import json
import re
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data import TARGET, load_data
from src.features import feature_matrix

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "model.joblib"
REPORTS = ROOT / "reports"


def build_models() -> dict:
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample",
            random_state=42, n_jobs=-1,
        ),
        "Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, class_weight="balanced", random_state=42,
        ),
    }


def best_threshold(model, X_train, y_train) -> float:
    """Pick the cut-off with the best F2 score on a validation split.
    F2 weights recall twice as much as precision: catching failures matters most."""
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.25, stratify=y_train, random_state=0
    )
    proba = model.fit(X_fit, y_fit).predict_proba(X_val)[:, 1]
    thresholds = np.arange(0.1, 0.9, 0.05)
    scores = [fbeta_score(y_val, (proba >= t).astype(int), beta=2) for t in thresholds]
    return round(float(thresholds[int(np.argmax(scores))]), 2)


def evaluate(model, X_test, y_test, threshold: float = 0.5) -> dict:
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    return {
        "threshold": threshold,
        "precision": round(precision_score(y_test, pred, zero_division=0), 3),
        "recall": round(recall_score(y_test, pred), 3),
        "f1": round(f1_score(y_test, pred), 3),
        "f2": round(fbeta_score(y_test, pred, beta=2), 3),
        "roc_auc": round(roc_auc_score(y_test, proba), 3),
    }


def train(df=None, save: bool = True) -> dict:
    df = load_data() if df is None else df
    X, y = feature_matrix(df), df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    results, fitted = {}, {}
    for name, model in build_models().items():
        threshold = best_threshold(model, X_train, y_train)
        model.fit(X_train, y_train)            # refit on the full training set
        results[name] = evaluate(model, X_test, y_test, threshold)
        fitted[name] = model
        print(f"{name:20s} {results[name]}")

    best_name = max(results, key=lambda n: results[n]["f2"])
    best = fitted[best_name]
    print(f"\nBest model: {best_name}")

    if save:
        MODEL_PATH.parent.mkdir(exist_ok=True)
        REPORTS.mkdir(exist_ok=True)
        joblib.dump({"model": best, "features": list(X.columns), "name": best_name,
                     "threshold": results[best_name]["threshold"]}, MODEL_PATH)
        (REPORTS / "metrics.json").write_text(json.dumps(
            {"best_model": best_name, "results": results,
             "rows": len(df), "failure_rate": round(float(y.mean()), 4)}, indent=2))
        save_charts(best, best_name, X_test, y_test, results[best_name]["threshold"])

    return {"best_model": best_name, "results": results}


def save_svg(fig, path: Path) -> None:
    """Save a chart as a compact SVG (rounded coordinates, no extra whitespace)."""
    fig.tight_layout()
    fig.savefig(path, metadata={"Date": None, "Creator": None})
    plt.close(fig)
    svg = path.read_text()
    svg = re.sub(r"(\d+\.\d)\d{3,}", r"\1", svg)  # coordinates 133.247512 -> 133.2
    svg = re.sub(r"\s*\n\s*", "\n", svg)
    path.write_text(svg)


def save_charts(model, name, X_test, y_test, threshold) -> None:
    # keep text as text and skip metadata -> small SVG files that render on GitHub
    plt.rcParams.update({"svg.fonttype": "none", "font.family": "sans-serif",
                         "font.sans-serif": ["DejaVu Sans", "Arial"], "svg.hashsalt": "smartpredict"})
    fig, ax = plt.subplots(figsize=(4.5, 4))
    pred = (model.predict_proba(X_test)[:, 1] >= threshold).astype(int)
    ConfusionMatrixDisplay.from_predictions(
        y_test, pred, display_labels=["OK", "Failure"], cmap="Blues", ax=ax, colorbar=False
    )
    ax.set_title(f"Confusion matrix - {name}")
    save_svg(fig, REPORTS / "confusion_matrix.svg")

    if hasattr(model, "feature_importances_"):
        imp = sorted(zip(model.feature_importances_, X_test.columns))
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.barh([c for _, c in imp], [v for v, _ in imp], color="#3b6ea5")
        ax.set_title("Which sensors predict failure?")
        ax.set_xlabel("Feature importance")
        save_svg(fig, REPORTS / "feature_importance.svg")


if __name__ == "__main__":
    train()
