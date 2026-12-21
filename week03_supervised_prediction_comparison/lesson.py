"""
Reproduction of Sheet 3: Hands-On Code Walkthrough.

The walkthrough uses:
- scikit-learn diabetes dataset for regression
- scikit-learn iris dataset for classification
- development-set cross-validation (the test set is held out)

Run:
    python lesson.py
"""

from sklearn.datasets import load_diabetes, load_iris
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split, cross_val_score

RANDOM_STATE = 42


def regression_walkthrough():
    X, y = load_diabetes(return_X_y=True)
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, random_state=RANDOM_STATE
    )

    regressors = {
        "dummy": DummyRegressor(strategy="mean"),
        "linear": LinearRegression(),
        "polynomial_degree_2": make_pipeline(
            PolynomialFeatures(2), LinearRegression()
        ),
    }

    print("REGRESSION — diabetes dataset")
    print(f"Development rows: {len(X_dev)} | Held-out test rows: {len(X_test)}")
    for name, model in regressors.items():
        scores = cross_val_score(
            model, X_dev, y_dev, cv=5, scoring="neg_mean_absolute_error"
        )
        print(name, "validation MAE", round(-scores.mean(), 2))


def classification_walkthrough():
    X, y = load_iris(return_X_y=True)
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, random_state=RANDOM_STATE, stratify=y
    )

    classifiers = {
        "dummy": DummyClassifier(strategy="most_frequent"),
        "logistic": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000)
        ),
        "knn": make_pipeline(
            StandardScaler(), KNeighborsClassifier(n_neighbors=5)
        ),
        "svm": make_pipeline(
            StandardScaler(), SVC(kernel="rbf")
        ),
    }

    print("\nCLASSIFICATION — iris dataset")
    print(f"Development rows: {len(X_dev)} | Held-out test rows: {len(X_test)}")
    for name, model in classifiers.items():
        scores = cross_val_score(
            model, X_dev, y_dev, cv=5, scoring="f1_macro"
        )
        print(name, "validation macro F1", round(scores.mean(), 3))


if __name__ == "__main__":
    regression_walkthrough()
    classification_walkthrough()
