
import numpy as np
import pandas as pd
import pytest

from src.train_churn_models import (
    ALL_FEATURES,
    create_preprocessor,
    evaluate_model,
)
from src.drift_detection import (
    calculate_numeric_psi,
    calculate_categorical_psi,
    interpret_psi,
)
import src.validate_backtest as backtest


# ---------------------------------------------------------
# 1. MODEL METRIC TESTS
# ---------------------------------------------------------

def test_model_metrics_are_valid():
    y_true = np.array([0, 1, 0, 1, 1, 0])
    probabilities = np.array([0.1, 0.8, 0.2, 0.7, 0.9, 0.3])

    metrics = evaluate_model(y_true, probabilities)

    assert set(metrics.keys()) == {
        "PR_AUC",
        "ROC_AUC",
        "Brier_Score",
    }

    for value in metrics.values():
        assert 0 <= value <= 1


def test_perfect_predictions_have_good_metrics():
    y_true = np.array([0, 0, 1, 1])
    probabilities = np.array([0.05, 0.10, 0.90, 0.95])

    metrics = evaluate_model(y_true, probabilities)

    assert metrics["PR_AUC"] == pytest.approx(1.0)
    assert metrics["ROC_AUC"] == pytest.approx(1.0)
    assert metrics["Brier_Score"] < 0.02


# ---------------------------------------------------------
# 2. MODEL PREPROCESSING TESTS
# ---------------------------------------------------------

def test_preprocessor_handles_unknown_country():
    train = pd.DataFrame({
        "Recency": [10, 20, 30, 40],
        "Frequency": [1, 2, 3, 4],
        "Monetary": [100, 200, 300, 400],
        "Total_Quantity": [5, 10, 15, 20],
        "Product_Variety": [2, 3, 4, 5],
        "Active_Days": [1, 2, 3, 4],
        "Average_Order_Value": [100, 100, 100, 100],
        "Customer_Tenure": [20, 30, 40, 50],
        "Country": ["UK", "France", "UK", "France"],
    })

    test = train.iloc[[0]].copy()
    test["Country"] = "New Country"

    preprocessor = create_preprocessor()

    preprocessor.fit(train[ALL_FEATURES])

    transformed = preprocessor.transform(test[ALL_FEATURES])

    assert transformed.shape[0] == 1
    assert transformed.shape[1] > 0
    assert np.isfinite(transformed).all()


# ---------------------------------------------------------
# 3. NUMERIC DRIFT TESTS
# ---------------------------------------------------------

def test_numeric_psi_is_zero_for_identical_data():
    values = pd.Series([10, 20, 30, 40, 50, 60])

    psi = calculate_numeric_psi(values, values)

    assert psi == pytest.approx(0.0, abs=1e-8)


def test_numeric_psi_detects_distribution_shift():
    reference = pd.Series(np.arange(100))
    current = pd.Series(np.arange(100) + 1000)

    psi = calculate_numeric_psi(reference, current)

    assert np.isfinite(psi)
    assert psi > 0.10


def test_numeric_psi_returns_nan_for_empty_data():
    reference = pd.Series([], dtype=float)
    current = pd.Series([10, 20, 30])

    psi = calculate_numeric_psi(reference, current)

    assert np.isnan(psi)


def test_numeric_psi_handles_constant_feature():
    reference = pd.Series([5, 5, 5, 5])
    current = pd.Series([5, 5, 5, 5])

    psi = calculate_numeric_psi(reference, current)

    assert psi == pytest.approx(0.0, abs=1e-8)


# ---------------------------------------------------------
# 4. CATEGORICAL DRIFT TESTS
# ---------------------------------------------------------

def test_categorical_psi_is_zero_for_identical_data():
    values = pd.Series(["UK", "France", "UK", "Germany"])

    psi = calculate_categorical_psi(values, values)

    assert psi == pytest.approx(0.0, abs=1e-8)


def test_categorical_psi_detects_category_shift():
    reference = pd.Series(["UK"] * 80 + ["France"] * 20)
    current = pd.Series(["France"] * 80 + ["UK"] * 20)

    psi = calculate_categorical_psi(reference, current)

    assert np.isfinite(psi)
    assert psi > 0


def test_categorical_psi_handles_missing_values():
    reference = pd.Series(["UK", "France", None, "UK"])
    current = pd.Series(["UK", None, "France", "UK"])

    psi = calculate_categorical_psi(reference, current)

    assert np.isfinite(psi)


# ---------------------------------------------------------
# 5. PSI INTERPRETATION TESTS
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "value, expected",
    [
        (0.05, "Low"),
        (0.15, "Moderate"),
        (0.30, "Significant"),
        (np.nan, "Not available"),
    ],
)
def test_psi_interpretation(value, expected):
    assert interpret_psi(value) == expected


# ---------------------------------------------------------
# 6. BACKTESTING / DATA LEAKAGE TESTS
# ---------------------------------------------------------

def make_backtest_data():
    rows = [
        # Historical training snapshot
        {
            "Cutoff_Date": "2011-03-01",
            "Label_End_Date": "2011-05-30",
            "Churn": 1,
        },
        # June test snapshot
        {
            "Cutoff_Date": "2011-06-01",
            "Label_End_Date": "2011-08-30",
            "Churn": 0,
        },
        # September test snapshot
        {
            "Cutoff_Date": "2011-09-01",
            "Label_End_Date": "2011-11-30",
            "Churn": 1,
        },
    ]

    return pd.DataFrame(rows)


def test_backtest_passes_with_chronological_data(monkeypatch):
    synthetic_data = make_backtest_data()

    monkeypatch.setattr(
        backtest.pd,
        "read_parquet",
        lambda path: synthetic_data.copy(),
    )

    # Should complete without raising an exception.
    backtest.validate_backtesting()


def test_backtest_rejects_incomplete_test_horizon(monkeypatch):
    synthetic_data = make_backtest_data()

    # Deliberately corrupt June test label end date.
    synthetic_data.loc[
        synthetic_data["Cutoff_Date"] == "2011-06-01",
        "Label_End_Date",
    ] = "2011-08-01"

    monkeypatch.setattr(
        backtest.pd,
        "read_parquet",
        lambda path: synthetic_data.copy(),
    )

    with pytest.raises(AssertionError):
        backtest.validate_backtesting()
