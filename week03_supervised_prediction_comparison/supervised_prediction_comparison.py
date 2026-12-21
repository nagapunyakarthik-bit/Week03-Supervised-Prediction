"""
Week 03 Practical Assignment: Supervised Prediction Comparison

Tasks:
1. Regression: Dummy, Linear, and Polynomial regression on synthetic data.
2. Classification: Logistic Regression, KNN, and SVM on the built-in Wine dataset.

Run:
    python supervised_prediction_comparison.py

Dependencies:
    pip install -r requirements.txt
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd

from sklearn.datasets import load_wine
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
RANDOM_STATE = 42


def run_regression():
    """Generate a small numeric dataset and compare regression baselines."""
    rng = np.random.default_rng(RANDOM_STATE)
    hours = np.arange(1, 21, dtype=float)
    # A mildly nonlinear relationship with reproducible noise.
    delivery_time = 18 + 2.4 * hours + 0.16 * hours**2 + rng.normal(0, 2.0, len(hours))
    X = hours.reshape(-1, 1)
    y = delivery_time

    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.25, random_state=RANDOM_STATE
    )

    models = {
        "DummyRegressor": DummyRegressor(strategy="mean"),
        "LinearRegression": LinearRegression(),
        "PolynomialRegression_degree2": Pipeline([
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("linear", LinearRegression())
        ])
    }

    validation_rows = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_val)
        validation_rows.append({
            "model": name,
            "MAE": mean_absolute_error(y_val, pred),
            "RMSE": mean_squared_error(y_val, pred) ** 0.5,
            "R2": r2_score(y_val, pred)
        })

    validation_df = pd.DataFrame(validation_rows).sort_values("RMSE")
    selected_name = validation_df.iloc[0]["model"]
    selected_model = models[selected_name]

    # Refit the selected configuration on all development data, then evaluate once.
    selected_model.fit(X_dev, y_dev)
    test_pred = selected_model.predict(X_test)
    test_df = pd.DataFrame({
        "study_hours": X_test.ravel(),
        "actual_delivery_time": y_test,
        "predicted_delivery_time": test_pred,
        "absolute_error": np.abs(y_test - test_pred)
    }).sort_values("study_hours")

    test_metrics = {
        "selected_model": selected_name,
        "MAE": float(mean_absolute_error(y_test, test_pred)),
        "RMSE": float(mean_squared_error(y_test, test_pred) ** 0.5),
        "R2": float(r2_score(y_test, test_pred)),
        "development_rows": int(len(X_dev)),
        "test_rows": int(len(X_test))
    }

    validation_df.to_csv(OUT / "regression_validation_comparison.csv", index=False)
    test_df.to_csv(OUT / "regression_heldout_predictions.csv", index=False)
    (OUT / "regression_test_metrics.json").write_text(
        json.dumps(test_metrics, indent=2), encoding="utf-8"
    )
    return validation_df, test_metrics, test_df


def run_classification():
    """Compare scaled classifiers on the built-in Wine dataset."""
    wine = load_wine()
    X_train_dev, X_test, y_train_dev, y_test = train_test_split(
        wine.data, wine.target, test_size=0.20,
        random_state=RANDOM_STATE, stratify=wine.target
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_dev, y_train_dev, test_size=0.25,
        random_state=RANDOM_STATE, stratify=y_train_dev
    )

    models = {
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=3000, random_state=RANDOM_STATE))
        ]),
        "KNN_k5": Pipeline([
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(n_neighbors=5))
        ]),
        "SVM_RBF": Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(kernel="rbf", C=1.0, gamma="scale"))
        ])
    }

    validation_rows = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_val)
        validation_rows.append({
            "model": name,
            "accuracy": accuracy_score(y_val, pred),
            "precision_weighted": precision_score(y_val, pred, average="weighted", zero_division=0),
            "recall_weighted": recall_score(y_val, pred, average="weighted", zero_division=0),
            "f1_weighted": f1_score(y_val, pred, average="weighted", zero_division=0)
        })

    validation_df = pd.DataFrame(validation_rows).sort_values(
        ["f1_weighted", "accuracy"], ascending=False
    )
    selected_name = validation_df.iloc[0]["model"]
    selected_model = models[selected_name]
    selected_model.fit(X_train_dev, y_train_dev)
    test_pred = selected_model.predict(X_test)

    test_metrics = {
        "selected_model": selected_name,
        "accuracy": float(accuracy_score(y_test, test_pred)),
        "precision_weighted": float(precision_score(y_test, test_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_test, test_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_test, test_pred, average="weighted", zero_division=0)),
        "development_rows": int(len(X_train_dev)),
        "test_rows": int(len(X_test))
    }

    pred_df = pd.DataFrame({
        "actual_class": y_test,
        "predicted_class": test_pred,
        "correct": y_test == test_pred
    })
    pred_df.to_csv(OUT / "classification_heldout_predictions.csv", index=False)
    validation_df.to_csv(OUT / "classification_validation_comparison.csv", index=False)
    (OUT / "classification_test_metrics.json").write_text(
        json.dumps(test_metrics, indent=2), encoding="utf-8"
    )
    labels = [str(x) for x in wine.target_names]
    report = classification_report(
        y_test, test_pred, target_names=labels, zero_division=0
    )
    (OUT / "classification_report.txt").write_text(report, encoding="utf-8")
    cm = confusion_matrix(y_test, test_pred)
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(
        OUT / "classification_confusion_matrix.csv"
    )
    return validation_df, test_metrics, pred_df


def run_boundary_checks():
    """Simple checks for valid prediction shapes and edge input behavior."""
    checks = []

    # Regression single-row input: fitted linear model should return one numeric value.
    reg = LinearRegression().fit(
        np.array([[1.0], [2.0], [3.0]]), np.array([3.0, 5.0, 7.0])
    )
    one_prediction = reg.predict(np.array([[4.0]]))
    checks.append({
        "case": "REG-01 single input row",
        "input": "[[4.0]]",
        "expected_behavior": "One numeric prediction is returned.",
        "actual_behavior": f"Prediction array shape = {one_prediction.shape}; value = {one_prediction[0]:.2f}",
        "result": "PASS" if one_prediction.shape == (1,) and np.isfinite(one_prediction[0]) else "FAIL"
    })

    # Classification single-row input using a scaled pipeline.
    wine = load_wine()
    clf = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=3000, random_state=RANDOM_STATE))
    ])
    clf.fit(wine.data, wine.target)
    one_class = clf.predict(wine.data[[0]])
    checks.append({
        "case": "CLS-01 single input row",
        "input": "First row from built-in Wine dataset",
        "expected_behavior": "One valid class label is returned.",
        "actual_behavior": f"Prediction shape = {one_class.shape}; predicted class = {int(one_class[0])}",
        "result": "PASS" if one_class.shape == (1,) and int(one_class[0]) in set(wine.target) else "FAIL"
    })

    # Invalid empty feature array is rejected by scikit-learn rather than silently predicted.
    try:
        clf.predict(np.empty((0, wine.data.shape[1])))
        empty_result = "Unexpectedly accepted empty input"
        status = "FAIL"
    except ValueError as exc:
        empty_result = f"ValueError raised as expected: {str(exc).splitlines()[0]}"
        status = "PASS"
    checks.append({
        "case": "CLS-02 empty input boundary",
        "input": "Array with zero rows and 13 features",
        "expected_behavior": "The estimator rejects empty input with a clear validation error.",
        "actual_behavior": empty_result,
        "result": status
    })

    pd.DataFrame(checks).to_csv(OUT / "boundary_test_report.csv", index=False)
    return checks


def main():
    reg_val, reg_test, reg_preds = run_regression()
    cls_val, cls_test, cls_preds = run_classification()
    checks = run_boundary_checks()

    summary = [
        "WEEK 03 — SUPERVISED PREDICTION COMPARISON",
        "",
        "REGRESSION VALIDATION COMPARISON",
        reg_val.to_string(index=False),
        "",
        "REGRESSION HELD-OUT METRICS",
        json.dumps(reg_test, indent=2),
        "",
        "CLASSIFICATION VALIDATION COMPARISON",
        cls_val.to_string(index=False),
        "",
        "CLASSIFICATION HELD-OUT METRICS",
        json.dumps(cls_test, indent=2),
        "",
        "BOUNDARY TESTS",
        pd.DataFrame(checks).to_string(index=False),
        "",
        "Interpretation:",
        "- Regression predicts a continuous numeric value (estimated delivery time).",
        "- Classification predicts a discrete category (Wine class 0, 1, or 2).",
        "- Validation data is used to select a model; the held-out test data is used for final evaluation.",
        "- Results apply only to these teaching datasets and this fixed split, not to a real delivery service."
    ]
    (OUT / "run_summary.txt").write_text("\n".join(summary), encoding="utf-8")
    print("\n".join(summary))
    print(f"\nSaved outputs to: {OUT}")


if __name__ == "__main__":
    main()
