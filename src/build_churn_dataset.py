
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "data" / "processed" / "cleaned_sales.parquet"
)

OUTPUT_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_DAYS = 180
CHURN_DAYS = 90

START_CUTOFF = "2010-06-01"
END_CUTOFF = "2011-09-01"


def build_churn_dataset():

    print("=" * 60)
    print("LEAKAGE-FREE CHURN DATASET GENERATION")
    print("=" * 60)

    df = pd.read_parquet(DATA_PATH)

    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

    # Generate monthly prediction cutoffs
    cutoffs = pd.date_range(
        start=START_CUTOFF,
        end=END_CUTOFF,
        freq="3MS"
    )

    all_snapshots = []

    for cutoff in cutoffs:

        feature_start = cutoff - pd.Timedelta(
            days=FEATURE_DAYS
        )

        label_end = cutoff + pd.Timedelta(
            days=CHURN_DAYS
        )

        # Only information available before prediction date
        history = df[df["InvoiceDate"] < cutoff].copy()

        # Customers active in previous 180 days
        recent_history = history[
            history["InvoiceDate"] >= feature_start
        ].copy()

        # Future period used ONLY for target generation
        future = df[
            (df["InvoiceDate"] >= cutoff) &
            (df["InvoiceDate"] < label_end)
        ]

        if recent_history.empty:
            continue

        # Customer features from past 180 days
        features = recent_history.groupby(
            "Customer ID"
        ).agg(
            Recency=(
                "InvoiceDate",
                lambda x: (cutoff - x.max()).days
            ),
            Frequency=("Invoice", "nunique"),
            Monetary=("Revenue", "sum"),
            Total_Quantity=("Quantity", "sum"),
            Product_Variety=("StockCode", "nunique"),
            Active_Days=("InvoiceDate", "nunique"),
            Country=("Country", lambda x: x.mode().iloc[0])
        ).reset_index()

        # Average order value
        features["Average_Order_Value"] = (
            features["Monetary"] /
            features["Frequency"]
        )

        # Customer tenure using historical data only
        first_purchase = (
            history.groupby("Customer ID")["InvoiceDate"]
            .min()
            .reset_index(name="First_Purchase")
        )

        features = features.merge(
            first_purchase,
            on="Customer ID",
            how="left"
        )

        features["Customer_Tenure"] = (
            cutoff - features["First_Purchase"]
        ).dt.days

        features.drop(
            columns=["First_Purchase"],
            inplace=True
        )

        # Target generation
        # A customer is churned if no purchase occurs
        # during the next 90 days.
        future_customers = set(
            future["Customer ID"].unique()
        )

        features["Churn"] = (
            ~features["Customer ID"].isin(future_customers)
        ).astype(int)

        features["Cutoff_Date"] = cutoff
        features["Label_End_Date"] = label_end

        all_snapshots.append(features)

        print(
            f"Cutoff: {cutoff.date()} | "
            f"Eligible customers: {len(features)} | "
            f"Churn rate: {features['Churn'].mean():.2%}"
        )

    # Combine monthly customer snapshots
    result = pd.concat(
        all_snapshots,
        ignore_index=True
    )

    # Save dataset
    output_path = OUTPUT_DIR / "churn_snapshots.parquet"

    result.to_parquet(
        output_path,
        index=False
    )

    print("\n" + "=" * 60)
    print("CHURN DATASET SUMMARY")
    print("=" * 60)

    print("Total customer snapshots:", len(result))
    print("Unique customers:", result["Customer ID"].nunique())
    print("Number of cutoffs:", result["Cutoff_Date"].nunique())

    print("\nOverall churn distribution:")
    print(result["Churn"].value_counts())

    print("\nOverall churn rate:")
    print(f"{result['Churn'].mean():.2%}")

    print("\nSaved:", output_path)
    print("\nCHURN DATASET CREATED SUCCESSFULLY!")


if __name__ == "__main__":
    build_churn_dataset()
