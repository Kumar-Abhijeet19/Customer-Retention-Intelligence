
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss
)
from sklearn.calibration import calibration_curve


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "churn_snapshots.parquet"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "data" / "outputs"
REPORT_DIR = BASE_DIR / "reports"

for folder in [MODEL_DIR, OUTPUT_DIR, REPORT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


TEST_CUTOFFS = [
    pd.Timestamp("2011-06-01"),
    pd.Timestamp("2011-09-01"),
]

NUMERIC_FEATURES = [
    "Recency",
    "Frequency",
    "Monetary",
    "Total_Quantity",
    "Product_Variety",
    "Active_Days",
    "Average_Order_Value",
    "Customer_Tenure",
]

CATEGORICAL_FEATURES = ["Country"]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def create_preprocessor():

    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                StandardScaler(),
                NUMERIC_FEATURES
            ),
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                ),
                CATEGORICAL_FEATURES
            )
        ]
    )


def create_models():

    # Model 1: Recency-only baseline
    recency_model = Pipeline([
        ("scaler", StandardScaler()),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                random_state=42
            )
        )
    ])

    # Model 2: Full-feature Logistic Regression
    logistic_model = Pipeline([
        ("preprocessor", create_preprocessor()),
        (
            "classifier",
            LogisticRegression(
                max_iter=1500,
                random_state=42
            )
        )
    ])

    # Model 3: Gradient Boosting
    boosting_model = Pipeline([
        ("preprocessor", create_preprocessor()),
        (
            "classifier",
            HistGradientBoostingClassifier(
                max_iter=150,
                learning_rate=0.08,
                max_leaf_nodes=15,
                l2_regularization=1.0,
                random_state=42
            )
        )
    ])

    return {
        "Recency_Baseline": (
            recency_model,
            ["Recency"]
        ),
        "Logistic_Regression": (
            logistic_model,
            ALL_FEATURES
        ),
        "Gradient_Boosting": (
            boosting_model,
            ALL_FEATURES
        )
    }


def evaluate_model(y_true, probabilities):

    return {
        "PR_AUC": average_precision_score(
            y_true,
            probabilities
        ),
        "ROC_AUC": roc_auc_score(
            y_true,
            probabilities
        ),
        "Brier_Score": brier_score_loss(
            y_true,
            probabilities
        )
    }


def main():

    print("=" * 65)
    print("CUSTOMER CHURN MODEL TRAINING")
    print("=" * 65)

    df = pd.read_parquet(DATA_PATH)

    df["Cutoff_Date"] = pd.to_datetime(df["Cutoff_Date"])
    df["Label_End_Date"] = pd.to_datetime(df["Label_End_Date"])

    results = []
    all_predictions = []

    for test_cutoff in TEST_CUTOFFS:

        print("\n" + "=" * 65)
        print("TEST CUTOFF:", test_cutoff.date())
        print("=" * 65)

        # Chronological training data with matured labels
        train = df[
            (df["Cutoff_Date"] < test_cutoff) &
            (df["Label_End_Date"] <= test_cutoff)
        ].copy()

        # Test data at the selected cutoff
        test = df[
            df["Cutoff_Date"] == test_cutoff
        ].copy()

        X_train = train[ALL_FEATURES]
        y_train = train["Churn"]

        X_test = test[ALL_FEATURES]
        y_test = test["Churn"]

        # Verify feature quality
        if X_train.isnull().any().any():
            raise ValueError("Missing values in training features!")

        if X_test.isnull().any().any():
            raise ValueError("Missing values in test features!")

        if not y_train.nunique() == 2:
            raise ValueError("Training data must contain both classes!")

        print("Training rows:", len(train))
        print("Testing rows:", len(test))
        print("Training churn rate:", f"{y_train.mean():.2%}")
        print("Testing churn rate:", f"{y_test.mean():.2%}")

        models = create_models()

        # Store calibration curve data
        calibration_results = {}

        for model_name, (model, selected_features) in models.items():

            print(f"\nTraining: {model_name}")

            model.fit(
                train[selected_features],
                y_train
            )

            probabilities = model.predict_proba(
                test[selected_features]
            )[:, 1]

            metrics = evaluate_model(
                y_test,
                probabilities
            )

            results.append({
                "Test_Cutoff": test_cutoff.date(),
                "Model": model_name,
                "Training_Rows": len(train),
                "Testing_Rows": len(test),
                **metrics
            })

            calibration_results[model_name] = (
                y_test,
                probabilities
            )

            print("PR-AUC:", round(metrics["PR_AUC"], 4))
            print("ROC-AUC:", round(metrics["ROC_AUC"], 4))
            print("Brier Score:", round(metrics["Brier_Score"], 4))

            # Save fitted model
            model_path = (
                MODEL_DIR /
                f"{model_name}_{test_cutoff.date()}.joblib"
            )

            joblib.dump(model, model_path)

            # Save customer-level predictions
            prediction_df = pd.DataFrame({
                "Customer ID": test["Customer ID"].values,
                "Cutoff_Date": test["Cutoff_Date"].values,
                "Actual_Churn": y_test.values,
                "Predicted_Churn_Probability": probabilities,
                "Model": model_name
            })

            all_predictions.append(prediction_df)

        # Calibration plot for this test cutoff
        plt.figure(figsize=(8, 6))

        for model_name, (actual, probabilities) in calibration_results.items():

            fraction_positive, mean_predicted = calibration_curve(
                actual,
                probabilities,
                n_bins=10,
                strategy="quantile"
            )

            plt.plot(
                mean_predicted,
                fraction_positive,
                marker="o",
                label=model_name
            )

        plt.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            label="Perfect Calibration"
        )

        plt.xlabel("Mean Predicted Churn Probability")
        plt.ylabel("Actual Churn Rate")
        plt.title(f"Calibration Curve - {test_cutoff.date()}")
        plt.legend()
        plt.grid(alpha=0.3)

        chart_path = (
            REPORT_DIR /
            f"calibration_{test_cutoff.date()}.png"
        )

        plt.tight_layout()
        plt.savefig(chart_path, dpi=150)
        plt.close()

        print("\nCalibration chart saved:", chart_path)

    # Save all evaluation metrics
    metrics_df = pd.DataFrame(results)

    metrics_path = OUTPUT_DIR / "model_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    # Save all test predictions
    predictions_df = pd.concat(
        all_predictions,
        ignore_index=True
    )

    predictions_path = OUTPUT_DIR / "model_predictions.csv"
    predictions_df.to_csv(predictions_path, index=False)

    print("\n" + "=" * 65)
    print("FINAL MODEL COMPARISON")
    print("=" * 65)

    print(
        metrics_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nMetrics saved:", metrics_path)
    print("Predictions saved:", predictions_path)
    print("\nMODEL TRAINING COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
