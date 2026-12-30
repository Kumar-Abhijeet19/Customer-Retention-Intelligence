
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "raw" / "online_retail_II.xlsx"
OUTPUT_DIR = BASE_DIR / "data" / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def review_data_quality():

    print("=" * 60)
    print("DETAILED TRANSACTION INVESTIGATION")
    print("=" * 60)

    sheets = pd.read_excel(DATA_PATH, sheet_name=None)
    df = pd.concat(sheets.values(), ignore_index=True)

    df.columns = df.columns.str.strip()
    df["Invoice"] = df["Invoice"].astype(str).str.strip()
    df["Is_Cancelled"] = (
        df["Invoice"].str.upper().str.startswith("C")
    )
    df["Revenue"] = df["Quantity"] * df["Price"]

    # 1. Duplicate transaction investigation
    original_columns = [
        "Invoice", "StockCode", "Description",
        "Quantity", "InvoiceDate", "Price",
        "Customer ID", "Country"
    ]

    duplicates = df[
        df.duplicated(subset=original_columns, keep=False)
    ].copy()

    duplicates = duplicates.sort_values(
        ["Invoice", "StockCode", "InvoiceDate"]
    )

    duplicates.to_csv(
        OUTPUT_DIR / "duplicate_samples.csv",
        index=False
    )

    print("\n1. DUPLICATE INVESTIGATION")
    print("Rows involved:", len(duplicates))
    print("Repeated rows beyond first occurrence:",
          df.duplicated(subset=original_columns).sum())

    print("\nSample duplicate records:")
    print(duplicates.head(10).to_string(index=False))

    # 2. Negative quantity without cancellation invoice
    other_negative = df[
        (df["Quantity"] < 0) &
        (~df["Is_Cancelled"])
    ].copy()

    other_negative.to_csv(
        OUTPUT_DIR / "other_negative_quantity.csv",
        index=False
    )

    print("\n2. NON-CANCELLED NEGATIVE QUANTITY")
    print("Rows:", len(other_negative))
    print("Revenue impact:", round(other_negative["Revenue"].sum(), 2))
    print(other_negative.head(10).to_string(index=False))

    # 3. Zero-price transaction investigation
    zero_price = df[df["Price"] == 0].copy()

    zero_price.to_csv(
        OUTPUT_DIR / "zero_price_transactions.csv",
        index=False
    )

    zero_summary = (
        zero_price.groupby(["StockCode", "Description"])
        .agg(
            Rows=("Invoice", "size"),
            Total_Quantity=("Quantity", "sum"),
            Unique_Invoices=("Invoice", "nunique")
        )
        .sort_values("Rows", ascending=False)
        .reset_index()
    )

    zero_summary.to_csv(
        OUTPUT_DIR / "zero_price_summary.csv",
        index=False
    )

    print("\n3. ZERO PRICE INVESTIGATION")
    print("Rows:", len(zero_price))
    print("\nMost frequent zero-price products:")
    print(zero_summary.head(15).to_string(index=False))

    # 4. Negative-price transaction investigation
    negative_price = df[df["Price"] < 0].copy()

    negative_price.to_csv(
        OUTPUT_DIR / "negative_price_transactions.csv",
        index=False
    )

    print("\n4. NEGATIVE PRICE INVESTIGATION")
    print("Rows:", len(negative_price))
    print(negative_price.to_string(index=False))

    print("\nINVESTIGATION COMPLETED!")
    print("Reports saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    review_data_quality()
