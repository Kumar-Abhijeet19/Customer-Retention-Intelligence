
from pathlib import Path

import joblib
import shap
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "churn_snapshots.parquet"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "data" / "outputs"
REPORT_DIR = BASE_DIR / "reports"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TEST_CUTOFF = pd.Timestamp("2011-09-01")


def main():

    print("=" * 65)
    print("SHAP MODEL EXPLAINABILITY")
    print("=" * 65)

    df = pd.read_parquet(DATA_PATH)
    df["Cutoff_Date"] = pd.to_datetime(df["Cutoff_Date"])

    # September test customers
    test = df[df["Cutoff_Date"] == TEST_CUTOFF].copy()

    # Load Gradient Boosting model
    model_path = (
        MODEL_DIR /
        "Gradient_Boosting_2011-09-01.joblib"
    )

    model = joblib.load(model_path)

    features = [
        "Recency",
        "Frequency",
        "Monetary",
        "Total_Quantity",
        "Product_Variety",
        "Active_Days",
        "Average_Order_Value",
        "Customer_Tenure",
        "Country"
    ]

    X_test = test[features].copy()

    print("Test customers:", len(X_test))

    # Transform features using fitted preprocessing pipeline
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    X_transformed = preprocessor.transform(X_test)

    feature_names = preprocessor.get_feature_names_out()

    X_transformed = pd.DataFrame(
        X_transformed,
        columns=feature_names,
        index=X_test.index
    )

    # Sample customers to keep SHAP computation manageable
    sample_size = min(500, len(X_transformed))
    X_sample = X_transformed.sample(
        n=sample_size,
        random_state=42
    )

    print("Calculating SHAP values for:", sample_size, "customers")

    explainer = shap.TreeExplainer(classifier)

    shap_values = explainer.shap_values(X_sample)

    # Handle possible multi-class/binary SHAP output shapes
    if isinstance(shap_values, list):
        shap_values = shap_values[-1]

    if getattr(shap_values, "ndim", 2) == 3:
        shap_values = shap_values[:, :, -1]

    # Global feature importance
    importance = pd.DataFrame({
        "Feature": feature_names,
        "Mean_Absolute_SHAP": abs(shap_values).mean(axis=0)
    })

    importance = importance.sort_values(
        "Mean_Absolute_SHAP",
        ascending=False
    )

    importance.to_csv(
        OUTPUT_DIR / "shap_feature_importance.csv",
        index=False
    )

    print("\nTOP 10 IMPORTANT FEATURES")
    print(importance.head(10).to_string(index=False))

    # Global importance chart
    plt.figure(figsize=(10, 7))

    top_features = importance.head(15).sort_values(
        "Mean_Absolute_SHAP"
    )

    plt.barh(
        top_features["Feature"],
        top_features["Mean_Absolute_SHAP"]
    )

    plt.xlabel("Mean Absolute SHAP Value")
    plt.title("Global Churn Model Feature Importance")
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "shap_global_importance.png",
        dpi=150
    )

    plt.close()

    # SHAP summary plot
    shap.summary_plot(
        shap_values,
        X_sample,
        show=False,
        max_display=15
    )

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "shap_summary.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    print("\nSHAP outputs saved successfully!")
    print("Feature importance CSV:", OUTPUT_DIR / "shap_feature_importance.csv")
    print("Global chart:", REPORT_DIR / "shap_global_importance.png")
    print("Summary chart:", REPORT_DIR / "shap_summary.png")


if __name__ == "__main__":
    main()
