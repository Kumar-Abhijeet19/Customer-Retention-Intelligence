
from pathlib import Path
import math

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

BASE_DIR = Path(__file__).resolve().parent.parent

SALES_PATH = BASE_DIR / "data" / "processed" / "cleaned_sales.parquet"
SNAPSHOT_PATH = BASE_DIR / "data" / "processed" / "churn_snapshots.parquet"
PREDICTION_PATH = BASE_DIR / "data" / "outputs" / "model_predictions.csv"

OUTPUT_DIR = BASE_DIR / "data" / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TEST_CUTOFFS = [
    pd.Timestamp("2011-06-01"),
    pd.Timestamp("2011-09-01"),
]

RETENTION_COST = 15.0
SAVE_RATE = 0.25
PROFIT_MARGIN = 0.30
CONTACT_CAPACITY = 0.20
N_BOOTSTRAPS = 1000


def calculate_profit(sample):

    contact_count = math.ceil(
        len(sample) * CONTACT_CAPACITY
    )

    targeted = sample.nlargest(
        contact_count,
        "Expected_Net_Value"
    )

    total_cost = len(targeted) * RETENTION_COST

    gross_value = (targeted["Actual_Churn"] * SAVE_RATE * PROFIT_MARGIN * targeted["Expected_Spend_90D"]).sum()

    return gross_value - total_cost


def main():

    print("=" * 65)
    print("BOOTSTRAP CONFIDENCE INTERVAL VALIDATION")
    print("=" * 65)

    rng = np.random.default_rng(42)

    sales = pd.read_parquet(SALES_PATH)
    snapshots = pd.read_parquet(SNAPSHOT_PATH)
    predictions = pd.read_csv(PREDICTION_PATH)

    sales["InvoiceDate"] = pd.to_datetime(sales["InvoiceDate"])
    snapshots["Cutoff_Date"] = pd.to_datetime(snapshots["Cutoff_Date"])
    predictions["Cutoff_Date"] = pd.to_datetime(
        predictions["Cutoff_Date"]
    )

    predictions = predictions[
        predictions["Model"] == "Logistic_Regression"
    ].copy()

    results = []

    for cutoff in TEST_CUTOFFS:

        print("\n" + "-" * 65)
        print("TEST CUTOFF:", cutoff.date())
        print("-" * 65)

        features = snapshots[
            snapshots["Cutoff_Date"] == cutoff
        ][["Customer ID"]].copy()

        preds = predictions[
            predictions["Cutoff_Date"] == cutoff
        ][[
            "Customer ID",
            "Actual_Churn",
            "Predicted_Churn_Probability"
        ]].copy()

        data = features.merge(
            preds,
            on="Customer ID",
            how="inner",
            validate="one_to_one"
        )

        spend_start = cutoff - pd.Timedelta(days=90)

        past_sales = sales[
            (sales["InvoiceDate"] >= spend_start) &
            (sales["InvoiceDate"] < cutoff)
        ]

        spend = (
            past_sales.groupby("Customer ID")["Revenue"]
            .sum()
            .reset_index(name="Expected_Spend_90D")
        )

        data = data.merge(
            spend,
            on="Customer ID",
            how="left",
            validate="one_to_one"
        )

        data["Expected_Spend_90D"] = (
            data["Expected_Spend_90D"].fillna(0)
        )

        data["Expected_Gross_Value"] = (
            data["Predicted_Churn_Probability"]
            * SAVE_RATE
            * PROFIT_MARGIN
            * data["Expected_Spend_90D"]
        )

        data["Expected_Net_Value"] = (
            data["Expected_Gross_Value"]
            - RETENTION_COST
        )

        # Original sample estimates
        original_profit = calculate_profit(data)

        original_pr_auc = average_precision_score(
            data["Actual_Churn"],
            data["Predicted_Churn_Probability"]
        )

        bootstrap_profits = []
        bootstrap_pr_auc = []

        for _ in range(N_BOOTSTRAPS):

            # Resample test customers with replacement
            indices = rng.integers(
                0,
                len(data),
                size=len(data)
            )

            sample = data.iloc[indices].copy()

            bootstrap_profits.append(
                calculate_profit(sample)
            )

            # PR-AUC requires both classes
            if sample["Actual_Churn"].nunique() == 2:

                bootstrap_pr_auc.append(
                    average_precision_score(
                        sample["Actual_Churn"],
                        sample["Predicted_Churn_Probability"]
                    )
                )

        profit_low, profit_high = np.percentile(
            bootstrap_profits,
            [2.5, 97.5]
        )

        pr_low, pr_high = np.percentile(
            bootstrap_pr_auc,
            [2.5, 97.5]
        )

        print("Original expected net profit: £", round(original_profit, 2))
        print(
            "95% profit CI: £",
            round(profit_low, 2),
            "to £",
            round(profit_high, 2)
        )

        print("Original PR-AUC:", round(original_pr_auc, 4))
        print(
            "95% PR-AUC CI:",
            round(pr_low, 4),
            "to",
            round(pr_high, 4)
        )

        results.append({
            "Test_Cutoff": cutoff.date(),
            "Original_Net_Profit": original_profit,
            "Profit_CI_Lower": profit_low,
            "Profit_CI_Upper": profit_high,
            "Original_PR_AUC": original_pr_auc,
            "PR_AUC_CI_Lower": pr_low,
            "PR_AUC_CI_Upper": pr_high,
            "Bootstrap_Iterations": N_BOOTSTRAPS
        })

    results_df = pd.DataFrame(results)

    output_path = OUTPUT_DIR / "bootstrap_confidence_intervals.csv"
    results_df.to_csv(output_path, index=False)

    print("\n" + "=" * 65)
    print("BOOTSTRAP RESULTS")
    print("=" * 65)

    print(
        results_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nSaved:", output_path)
    print("\nBOOTSTRAP VALIDATION COMPLETED!")


if __name__ == "__main__":
    main()
