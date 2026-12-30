
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import math

ROOT = Path(__file__).resolve().parents[1]

PREDICTIONS_FILE = ROOT / "data/outputs/model_predictions.csv"
SALES_FILE = ROOT / "data/processed/cleaned_sales.parquet"

OUTPUT_FILE = ROOT / "data/outputs/sensitivity_analysis.csv"
REPORT_DIR = ROOT / "reports"

RETENTION_COST = 15
CONTACT_CAPACITY = 0.20

SAVE_RATES = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
MARGINS = [0.10, 0.20, 0.30, 0.40, 0.50]

print("=" * 65)
print("RETENTION STRATEGY - SENSITIVITY ANALYSIS")
print("=" * 65)

predictions = pd.read_csv(PREDICTIONS_FILE)
sales = pd.read_parquet(SALES_FILE)

predictions["Cutoff_Date"] = pd.to_datetime(
    predictions["Cutoff_Date"]
)
sales["InvoiceDate"] = pd.to_datetime(sales["InvoiceDate"])

def normalize_customer_id(series):
    return (
        series.astype(str)
        .str.replace(r"\.0$", "", regex=True)
    )

predictions["Customer ID"] = normalize_customer_id(
    predictions["Customer ID"]
)
sales["Customer ID"] = normalize_customer_id(
    sales["Customer ID"]
)

# Use only Logistic Regression predictions
predictions = predictions[
    predictions["Model"] == "Logistic_Regression"
].copy()

results = []

for cutoff in sorted(predictions["Cutoff_Date"].unique()):

    cutoff = pd.Timestamp(cutoff)

    print(f"\nProcessing cutoff: {cutoff.date()}")

    test = predictions[
        predictions["Cutoff_Date"] == cutoff
    ].copy()

    # Previous 90-day sales only
    start_date = cutoff - pd.Timedelta(days=90)

    recent_sales = sales[
        (sales["InvoiceDate"] >= start_date)
        & (sales["InvoiceDate"] < cutoff)
    ].copy()

    recent_sales["Revenue"] = (
        recent_sales["Quantity"] * recent_sales["Price"]
    )

    customer_spend = (
        recent_sales.groupby("Customer ID")["Revenue"]
        .sum()
        .reset_index(name="Expected_Spend_90D")
    )

    test = test.merge(
        customer_spend,
        on="Customer ID",
        how="left"
    )

    test["Expected_Spend_90D"] = (
        test["Expected_Spend_90D"].fillna(0)
    )

    test["Predicted_Churn_Probability"] = (
        test["Predicted_Churn_Probability"].clip(0, 1)
    )

    target_count = max(
        1,
        math.ceil(len(test) * CONTACT_CAPACITY)
    )

    for save_rate in SAVE_RATES:
        for margin in MARGINS:

            test["Expected_Gross_Value"] = (
                test["Predicted_Churn_Probability"]
                * save_rate
                * margin
                * test["Expected_Spend_90D"]
            )

            test["Expected_Net_Value"] = (
                test["Expected_Gross_Value"]
                - RETENTION_COST
            )

            targeted = test.nlargest(
                target_count,
                "Expected_Net_Value"
            )

            gross_profit = targeted[
                "Expected_Gross_Value"
            ].sum()

            total_cost = (
                len(targeted) * RETENTION_COST
            )

            net_profit = gross_profit - total_cost

            roi = (
                (net_profit / total_cost) * 100
                if total_cost > 0 else 0
            )

            results.append({
                "Cutoff_Date": cutoff.date(),
                "Save_Rate": save_rate,
                "Profit_Margin": margin,
                "Customers_Targeted": len(targeted),
                "Expected_Gross_Value": gross_profit,
                "Retention_Cost": total_cost,
                "Expected_Net_Profit": net_profit,
                "ROI_Percent": roi,
                "Profitable": net_profit > 0
            })

results_df = pd.DataFrame(results)

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

results_df.to_csv(OUTPUT_FILE, index=False)

# Generate one heatmap for each cutoff
for cutoff in sorted(results_df["Cutoff_Date"].unique()):

    subset = results_df[
        results_df["Cutoff_Date"] == cutoff
    ]

    pivot = subset.pivot(
        index="Save_Rate",
        columns="Profit_Margin",
        values="Expected_Net_Profit"
    )

    plt.figure(figsize=(9, 6))

    plt.imshow(
        pivot.values,
        aspect="auto",
        origin="lower"
    )

    plt.colorbar(label="Expected Net Profit (£)")

    plt.xticks(
        range(len(pivot.columns)),
        [f"{x:.0%}" for x in pivot.columns]
    )

    plt.yticks(
        range(len(pivot.index)),
        [f"{x:.0%}" for x in pivot.index]
    )

    plt.xlabel("Profit Margin")
    plt.ylabel("Save Rate")

    plt.title(
        f"Retention Profit Sensitivity - {cutoff}"
    )

    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            value = pivot.iloc[i, j]
            plt.text(
                j, i, f"£{value:,.0f}",
                ha="center",
                va="center",
                fontsize=8
            )

    plt.tight_layout()

    chart_path = (
        REPORT_DIR /
        f"sensitivity_{cutoff}.png"
    )

    plt.savefig(chart_path, dpi=150)
    plt.close()

# Best and worst scenarios
print("\n" + "=" * 65)
print("SENSITIVITY ANALYSIS SUMMARY")
print("=" * 65)

for cutoff in sorted(results_df["Cutoff_Date"].unique()):

    subset = results_df[
        results_df["Cutoff_Date"] == cutoff
    ]

    best = subset.loc[
        subset["Expected_Net_Profit"].idxmax()
    ]

    worst = subset.loc[
        subset["Expected_Net_Profit"].idxmin()
    ]

    print(f"\nCutoff: {cutoff}")
    print(
        f"Best scenario: Save rate={best['Save_Rate']:.0%}, "
        f"Margin={best['Profit_Margin']:.0%}"
    )
    print(
        f"Best expected net profit: "
        f"£{best['Expected_Net_Profit']:,.2f}"
    )
    print(
        f"Worst expected net profit: "
        f"£{worst['Expected_Net_Profit']:,.2f}"
    )

print("\nSaved:", OUTPUT_FILE)
print("Heatmaps saved in:", REPORT_DIR)
print("\nSENSITIVITY ANALYSIS COMPLETED!")
