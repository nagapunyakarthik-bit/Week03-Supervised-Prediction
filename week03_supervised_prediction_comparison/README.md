# Week 03 — Supervised Prediction Comparison

## Objective
This practical compares supervised learning methods for two different target types:
- **Regression:** estimate a continuous numeric delivery-time value.
- **Classification:** predict one of the three classes in the built-in Wine dataset.

The work is a small, reproducible teaching experiment. It does not claim that the models are suitable for a real store or real delivery operations.

## Project structure

```text
week03_supervised_prediction_comparison/
├── lesson.py                         # Sheet 3 walkthrough reproduction
├── supervised_prediction_comparison.py
├── requirements.txt
├── README.md
└── outputs/
    ├── regression_validation_comparison.csv
    ├── regression_heldout_predictions.csv
    ├── regression_test_metrics.json
    ├── classification_validation_comparison.csv
    ├── classification_heldout_predictions.csv
    ├── classification_test_metrics.json
    ├── classification_report.txt
    ├── classification_confusion_matrix.csv
    ├── boundary_test_report.csv
    └── run_summary.txt
```

## Sheet 3 walkthrough reproduction

The `lesson.py` file reproduces the visible walkthrough structure from Sheet 3:
- Diabetes teaching dataset: Dummy Regressor, Linear Regression and degree-2 polynomial regression.
- Iris teaching dataset: Dummy Classifier, Logistic Regression, KNN and RBF SVM.
- A fixed development/held-out split is made; 5-fold cross-validation is run on development data only.
- Regression uses negative mean absolute error scoring and prints positive validation MAE.
- Classification uses macro F1.

Run it with:

```bash
python lesson.py
```

Its actual console output is saved as `outputs/lesson_walkthrough_output.txt`. The screenshots show the datasets, estimator choices and validation approach; where the original code text was not legible, this is a runnable reproduction of the visible workflow rather than a verbatim transcription.

## Dataset and data provenance
- Regression data: self-generated synthetic dataset of 20 numeric examples. The input is a single numeric feature (`study_hours`, used here as a simple numeric predictor) and the target is a generated continuous value (`delivery_time`). A fixed random seed makes the generated values repeatable.
- Classification data: `load_wine()` from scikit-learn's built-in toy datasets. It contains 178 observations, 13 numeric features and 3 target classes. The dataset is loaded locally through scikit-learn; no external download is required by this script.

## Algorithms
### Regression
1. `DummyRegressor(strategy="mean")` — baseline that predicts the mean target from the training data.
2. `LinearRegression` — fits a straight-line relationship.
3. `PolynomialFeatures(degree=2)` + `LinearRegression` — allows a quadratic relationship.

Models are compared on the same validation rows using MAE, RMSE and R². The model with the lowest validation RMSE is selected. It is refitted on the complete development data and evaluated on the held-out test set.

### Classification
1. Logistic Regression
2. K-Nearest Neighbors (KNN, k=5)
3. Support Vector Machine (SVM with RBF kernel)

Each classifier uses `StandardScaler` inside a scikit-learn `Pipeline`, so scaling is learned only from the training portion of each fit and does not leak validation/test information. Models are compared on the same validation rows using weighted precision, weighted recall, weighted F1 and accuracy. The highest weighted F1 is selected; ties are broken by accuracy. The selected model is refitted on all development data and evaluated on the held-out test set.

## Split strategy
- Regression: 75% development / 25% held-out test; the development data is further split into training and validation.
- Classification: 80% development / 20% held-out test, stratified by class; the development data is further split into training and validation, also stratified.
- Random state: 42.

## Setup and execution

Use Python 3.10 or later.

```bash
# 1. Open this folder in VS Code
# 2. (Recommended) create and activate a virtual environment
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# 3. Install dependencies
python -m pip install -r requirements.txt

# 4. Run
python lesson.py
python supervised_prediction_comparison.py
```

The script prints a summary and saves reproducible CSV, JSON and text evidence inside `outputs/`.

## Results
The actual results are stored in `outputs/run_summary.txt` and the individual metric files. Do not replace these with example numbers. Your results may differ slightly if you change library versions, data generation, random state or model settings.

## Boundary / failure tests
`outputs/boundary_test_report.csv` records:
- one-row regression prediction: verifies one numeric prediction is returned;
- one-row classification prediction: verifies one valid class label is returned;
- empty classification input: verifies that scikit-learn rejects an input with zero rows.

## Observations and limitations
- Regression returns a number because the target is continuous. Classification returns a class label because the target is categorical.
- The selected model is only the best among the tested candidates on this particular validation split and metric; it is not universally best.
- The synthetic regression dataset is very small and generated for demonstration. Its relationship is deliberately simple and does not represent measured store data.
- The Wine dataset is a small teaching dataset. Results should not be generalized to unrelated real-world classification tasks.
- A single random split can produce different rankings from another split. Cross-validation or repeated experiments would provide a more stable estimate.
- The held-out test set is used only after model selection.

## Reproducibility
The script fixes `random_state=42` and uses a NumPy random generator with seed 42. Record the Python and package versions if your environment differs. To inspect versions:

```bash
python --version
python -m pip show numpy pandas scikit-learn
```
