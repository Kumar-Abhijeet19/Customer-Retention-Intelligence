
from pathlib import Path
import math
import pandas as pd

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


def main():

    print("=" * 65)
    print("RETENTION BUDGET OPTIMIZATION")
    print("=" * 65)

    sales = pd.read_parquet(SALES_PATH)
    snapshots = pd.read_parquet(SNAPSHOT_PATH)
    predictions = pd.read_csv(PREDICTION_PATH)

    sales["InvoiceDate"] = pd.to_datetime(sales["InvoiceDate"])
    snapshots["Cutoff_Date"] = pd.to_datetime(snapshots["Cutoff_Date"])
    predictions["Cutoff_Date"] = pd.to_datetime(
        predictions["Cutoff_Date"]
    )

    # Use Logistic Regression probabilities
    predictions = predictions[
        predictions["Model"] == "Logistic_Regression"
    ].copy()

    all_results = []

    for cutoff in TEST_CUTOFFS:

        print("\n" + "-" * 65)
        print("TEST CUTOFF:", cutoff.date())
        print("-" * 65)

        # Customer features at this cutoff
        customer_features = snapshots[
            snapshots["Cutoff_Date"] == cutoff
        ][["Customer ID", "Recency"]].copy()

        # Predictions at this cutoff
        customer_predictions = predictions[
            predictions["Cutoff_Date"] == cutoff
        ][[
            "Customer ID",
            "Actual_Churn",
            "Predicted_Churn_Probability"
        ]].copy()

        data = customer_features.merge(
            customer_predictions,
            on="Customer ID",
            how="inner",
            validate="one_to_one"
        )

        # Expected spend uses only the 90 days BEFORE cutoff
        spend_start = cutoff - pd.Timedelta(days=90)

        past_sales = sales[
            (sales["InvoiceDate"] >= spend_start) &
            (sales["InvoiceDate"] < cutoff)
        ]

        spend_90d = (
            past_sales.groupby("Customer ID")["Revenue"]
            .sum()
            .reset_index(name="Expected_Spend_90D")
        )

        data = data.merge(
            spend_90d,
            on="Customer ID",
            how="left",
            validate="one_to_one"
        )

        data["Expected_Spend_90D"] = (
            data["Expected_Spend_90D"].fillna(0)
        )

        # Expected retained contribution before contact cost
        data["Expected_Gross_Value"] = (
            data["Predicted_Churn_Probability"]
            * SAVE_RATE
            * PROFIT_MARGIN
            * data["Expected_Spend_90D"]
        )

        data["Realised_Gross"] = data["Actual_Churn"] * SAVE_RATE * PROFIT_MARGIN * data["Expected_Spend_90D"]
        # Expected net value per contacted customer
        data["Expected_Net_Value"] = (
            data["Expected_Gross_Value"]
            - RETENTION_COST
        )

        # Same contact capacity for all policies
        contact_count = math.ceil(
            len(data) * CONTACT_CAPACITY
        )

        policies = {
            "Recency_Policy": "Recency",
            "Churn_Probability_Policy": (
                "Predicted_Churn_Probability"
            ),
            "Expected_Value_Policy": "Expected_Net_Value"
        }

        print("Eligible customers:", len(data))
        print("Contact capacity:", contact_count)

        for policy_name, ranking_column in policies.items():

            targeted = (
                data.sort_values(
                    ranking_column,
                    ascending=False
                )
                .head(contact_count)
                .copy()
            )

            total_cost = len(targeted) * RETENTION_COST

            expected_gross_value = (
                targeted["Realised_Gross"].sum()
            )

            expected_net_profit = (
                expected_gross_value - total_cost
            )

            roi = (
                expected_net_profit / total_cost
                if total_cost > 0 else 0
            )

            observed_churn_rate = (
                targeted["Actual_Churn"].mean()
            )

            all_results.append({
                "Test_Cutoff": cutoff.date(),
                "Policy": policy_name,
                "Customers_Targeted": len(targeted),
                "Contact_Cost": total_cost,
                "Expected_Gross_Value": expected_gross_value,
                "Expected_Net_Profit": expected_net_profit,
                "ROI": roi,
                "Observed_Churn_Rate": observed_churn_rate
            })

            print("\nPolicy:", policy_name)
            print("Customers targeted:", len(targeted))
            print("Contact cost: £", round(total_cost, 2))
            print(
                "Expected gross value: £",
                round(expected_gross_value, 2)
            )
            print(
                "Expected net profit: £",
                round(expected_net_profit, 2)
            )
            print("ROI:", f"{roi:.2%}")
            print(
                "Observed churn rate:",
                f"{observed_churn_rate:.2%}"
            )

    results = pd.DataFrame(all_results)

    output_path = OUTPUT_DIR / "budget_optimization_results.csv"
    results.to_csv(output_path, index=False)

    print("\n" + "=" * 65)
    print("FINAL POLICY COMPARISON")
    print("=" * 65)

    print(
        results.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nSaved:", output_path)
    print("\nBUDGET OPTIMIZATION COMPLETED!")


if __name__ == "__main__":
    main()
