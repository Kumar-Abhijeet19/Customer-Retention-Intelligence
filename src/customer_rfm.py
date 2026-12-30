
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "data" / "processed" / "cleaned_sales.parquet"
)

OUTPUT_DIR = BASE_DIR / "data" / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def create_rfm():

    print("=" * 60)
    print("CUSTOMER RETENTION - RFM ANALYSIS")
    print("=" * 60)

    df = pd.read_parquet(DATA_PATH)

    # Reference date: day after the last transaction
    snapshot_date = df["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)

    # Customer-level aggregation
    rfm = df.groupby("Customer ID").agg(
        First_Purchase=("InvoiceDate", "min"),
        Last_Purchase=("InvoiceDate", "max"),
        Frequency=("Invoice", "nunique"),
        Monetary=("Revenue", "sum"),
        Total_Quantity=("Quantity", "sum"),
        Country=("Country", lambda x: x.mode().iloc[0])
    ).reset_index()

    # Calculate Recency
    rfm["Recency"] = (
        snapshot_date - rfm["Last_Purchase"].dt.normalize()
    ).dt.days

    # Additional metrics
    rfm["Customer_Tenure"] = (
        rfm["Last_Purchase"] - rfm["First_Purchase"]
    ).dt.days

    rfm["Average_Order_Value"] = (
        rfm["Monetary"] / rfm["Frequency"]
    )

    # RFM scores: 1 to 5
    # Higher recency score means more recent purchase
    rfm["R_Score"] = pd.qcut(
        rfm["Recency"].rank(method="first"),
        5,
        labels=[5, 4, 3, 2, 1]
    ).astype(int)

    rfm["F_Score"] = pd.qcut(
        rfm["Frequency"].rank(method="first"),
        5,
        labels=[1, 2, 3, 4, 5]
    ).astype(int)

    rfm["M_Score"] = pd.qcut(
        rfm["Monetary"].rank(method="first"),
        5,
        labels=[1, 2, 3, 4, 5]
    ).astype(int)

    rfm["RFM_Score"] = (
        rfm["R_Score"].astype(str) +
        rfm["F_Score"].astype(str) +
        rfm["M_Score"].astype(str)
    )

    # Simple descriptive customer segments
    def assign_segment(row):

        if row["R_Score"] >= 4 and row["F_Score"] >= 4:
            return "Loyal Customers"

        elif row["R_Score"] >= 4:
            return "Recent Customers"

        elif row["R_Score"] <= 2 and row["F_Score"] >= 3:
            return "At Risk"

        elif row["R_Score"] <= 2:
            return "Inactive Customers"

        else:
            return "Regular Customers"

    rfm["Segment"] = rfm.apply(assign_segment, axis=1)

    # Save customer-level dataset
    output_path = OUTPUT_DIR / "customer_rfm.csv"
    rfm.to_csv(output_path, index=False)

    print("\nRFM SUMMARY")
    print("Total customers:", len(rfm))
    print("Average Recency:", round(rfm["Recency"].mean(), 2))
    print("Average Frequency:", round(rfm["Frequency"].mean(), 2))
    print("Average Monetary:", round(rfm["Monetary"].mean(), 2))

    print("\nCUSTOMER SEGMENTS")
    print(rfm["Segment"].value_counts().to_string())

    print("\nTOP 10 CUSTOMERS BY MONETARY VALUE")
    print(
        rfm.nlargest(10, "Monetary")[
            ["Customer ID", "Recency", "Frequency",
             "Monetary", "RFM_Score", "Segment"]
        ].to_string(index=False)
    )

    print("\nSaved:", output_path)
    print("\nRFM ANALYSIS COMPLETED!")


if __name__ == "__main__":
    create_rfm()
