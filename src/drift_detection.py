
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "churn_snapshots.parquet"
OUTPUT_DIR = BASE_DIR / "data" / "outputs"
REPORT_DIR = BASE_DIR / "reports"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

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


def calculate_numeric_psi(reference, current, bins=10):

    reference = pd.to_numeric(
        reference, errors="coerce"
    ).dropna()

    current = pd.to_numeric(
        current, errors="coerce"
    ).dropna()

    if reference.empty or current.empty:
        return np.nan

    
    # Create quantile-based bins from reference data only
    quantiles = np.linspace(0, 1, bins + 1)

    edges = np.unique(
        reference.quantile(quantiles).to_numpy()
    ).astype(float)

    # Handle constant or nearly constant features
    if len(edges) < 2:
        edges = np.array(
            [
                float(reference.min()) - 1.0,
                float(reference.max()) + 1.0
            ],
            dtype=float
        )

    edges[0] = -np.inf
    edges[-1] = np.inf

    reference_bins = pd.cut(
        reference,
        bins=edges,
        include_lowest=True
    )

    current_bins = pd.cut(
        current,
        bins=edges,
        include_lowest=True
    )

    reference_counts = (
        reference_bins.value_counts(sort=False)
    )

    current_counts = (
        current_bins.value_counts(sort=False)
    )

    reference_pct = (
        reference_counts / len(reference)
    ).to_numpy()

    current_pct = (
        current_counts / len(current)
    ).to_numpy()

    epsilon = 0.0001

    reference_pct = np.clip(
        reference_pct, epsilon, None
    )

    current_pct = np.clip(
        current_pct, epsilon, None
    )

    psi = np.sum(
        (current_pct - reference_pct)
        * np.log(current_pct / reference_pct)
    )

    return float(psi)


def calculate_categorical_psi(reference, current, top_n=10):

    reference = reference.fillna("Unknown").astype(str)
    current = current.fillna("Unknown").astype(str)

    # Use categories learned from training/reference data
    top_categories = reference.value_counts().head(top_n).index

    reference_grouped = reference.where(
        reference.isin(top_categories), "Other"
    )

    current_grouped = current.where(
        current.isin(top_categories), "Other"
    )

    categories = list(top_categories) + ["Other"]

    reference_counts = (
        reference_grouped.value_counts()
        .reindex(categories, fill_value=0)
    )

    current_counts = (
        current_grouped.value_counts()
        .reindex(categories, fill_value=0)
    )

    reference_pct = (
        reference_counts / len(reference)
    ).to_numpy()

    current_pct = (
        current_counts / len(current)
    ).to_numpy()

    epsilon = 0.0001

    reference_pct = np.clip(
        reference_pct, epsilon, None
    )

    current_pct = np.clip(
        current_pct, epsilon, None
    )

    psi = np.sum(
        (current_pct - reference_pct)
        * np.log(current_pct / reference_pct)
    )

    return float(psi)


def interpret_psi(value):

    if pd.isna(value):
        return "Not available"

    if value < 0.10:
        return "Low"

    if value < 0.25:
        return "Moderate"

    return "Significant"


def main():

    print("=" * 65)
    print("CUSTOMER DATA DRIFT DETECTION")
    print("=" * 65)

    df = pd.read_parquet(DATA_PATH)

    df["Cutoff_Date"] = pd.to_datetime(df["Cutoff_Date"])
    df["Label_End_Date"] = pd.to_datetime(df["Label_End_Date"])

    results = []

    for test_cutoff in TEST_CUTOFFS:

        print("\n" + "-" * 65)
        print("TEST CUTOFF:", test_cutoff.date())
        print("-" * 65)

        # Reference data: only historical snapshots
        # whose labels were mature by the test cutoff
        reference = df[
            (df["Cutoff_Date"] < test_cutoff) &
            (df["Label_End_Date"] <= test_cutoff)
        ].copy()

        # Current data: customers at the test cutoff
        current = df[
            df["Cutoff_Date"] == test_cutoff
        ].copy()

        print("Reference snapshots:", len(reference))
        print("Current snapshots:", len(current))

        if reference.empty or current.empty:
            raise ValueError("Reference or current data is empty!")

        # Numeric feature drift
        for feature in NUMERIC_FEATURES:

            psi = calculate_numeric_psi(
                reference[feature],
                current[feature]
            )

            results.append({
                "Test_Cutoff": test_cutoff.date(),
                "Feature": feature,
                "PSI": psi,
                "Drift_Level": interpret_psi(psi)
            })

        # Categorical feature drift
        country_psi = calculate_categorical_psi(
            reference["Country"],
            current["Country"]
        )

        results.append({
            "Test_Cutoff": test_cutoff.date(),
            "Feature": "Country",
            "PSI": country_psi,
            "Drift_Level": interpret_psi(country_psi)
        })

        print(
            "Reference churn rate:",
            f"{reference['Churn'].mean():.2%}"
        )

        print(
            "Current churn rate:",
            f"{current['Churn'].mean():.2%}"
        )

    results_df = pd.DataFrame(results)

    output_path = OUTPUT_DIR / "drift_report.csv"
    results_df.to_csv(output_path, index=False)

    print("\n" + "=" * 65)
    print("DRIFT REPORT")
    print("=" * 65)

    print(
        results_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    # Create one chart for each test cutoff
    for test_cutoff in TEST_CUTOFFS:

        cutoff_results = results_df[
            results_df["Test_Cutoff"] == test_cutoff.date()
        ].sort_values("PSI")

        plt.figure(figsize=(10, 6))

        plt.barh(
            cutoff_results["Feature"],
            cutoff_results["PSI"]
        )

        plt.axvline(
            0.10,
            linestyle="--",
            label="Low / Moderate threshold"
        )

        plt.axvline(
            0.25,
            linestyle="--",
            label="Moderate / Significant threshold"
        )

        plt.xlabel("Population Stability Index")
        plt.title(f"Feature Drift - {test_cutoff.date()}")
        plt.legend()
        plt.tight_layout()

        chart_path = (
            REPORT_DIR /
            f"drift_{test_cutoff.date()}.png"
        )

        plt.savefig(chart_path, dpi=150)
        plt.close()

        print("\nChart saved:", chart_path)

    print("\nDrift report saved:", output_path)
    print("\nDRIFT DETECTION COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
