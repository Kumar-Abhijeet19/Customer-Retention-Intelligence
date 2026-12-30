
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "raw" / "online_retail_II.xlsx"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR = BASE_DIR / "data" / "outputs"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def clean_dataset():

    print("=" * 60)
    print("CUSTOMER RETENTION - DATA CLEANING")
    print("=" * 60)

    # Load original dataset
    sheets = pd.read_excel(DATA_PATH, sheet_name=None)
    df = pd.concat(sheets.values(), ignore_index=True)

    df.columns = df.columns.str.strip()
    original_rows = len(df)

    print("\nOriginal rows:", original_rows)

    # Standardize columns
    df["Invoice"] = df["Invoice"].astype(str).str.strip()
    df["Country"] = df["Country"].astype(str).str.strip()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

    # Standardize mixed data types
    df["StockCode"] = df["StockCode"].astype(str)
    df["Description"] = df["Description"].fillna("").astype(str)
    df["Country"] = df["Country"].astype(str)

    df["Is_Cancelled"] = (
        df["Invoice"].str.upper().str.startswith("C")
    )

    df["Revenue"] = df["Quantity"] * df["Price"]

    # Save audit counts before cleaning
    audit = []

    def add_audit(category, rows, revenue):
        audit.append({
            "Category": category,
            "Rows": int(rows),
            "Revenue": round(float(revenue), 2)
        })

    add_audit(
        "Original dataset",
        len(df),
        df["Revenue"].sum()
    )

    # Remove exact duplicates
    before = len(df)
    rev0 = df["Revenue"].sum()
    df = df.drop_duplicates(
        subset=[
            "Invoice", "StockCode", "Description",
            "Quantity", "InvoiceDate", "Price",
            "Customer ID", "Country"
        ]
    ).copy()

    add_audit(
        "Exact duplicates removed",
        before - len(df),
        rev0 - df["Revenue"].sum()
    )

    # Identify transaction categories
    df["Transaction_Category"] = "OTHER"

    df.loc[
        df["Customer ID"].isna(),
        "Transaction_Category"
    ] = "MISSING_CUSTOMER_ID"

    df.loc[
        df["Is_Cancelled"],
        "Transaction_Category"
    ] = "CANCELLATION"

    df.loc[
        (~df["Is_Cancelled"]) &
        (df["Quantity"] < 0),
        "Transaction_Category"
    ] = "NEGATIVE_QUANTITY_ADJUSTMENT"

    df.loc[
        (~df["Is_Cancelled"]) &
        (df["Price"] < 0),
        "Transaction_Category"
    ] = "NEGATIVE_PRICE_ADJUSTMENT"

    df.loc[
        (~df["Is_Cancelled"]) &
        (df["Quantity"] > 0) &
        (df["Price"] == 0),
        "Transaction_Category"
    ] = "ZERO_PRICE"

    df.loc[
        (~df["Is_Cancelled"]) &
        (df["Customer ID"].notna()) &
        (df["Quantity"] > 0) &
        (df["Price"] > 0),
        "Transaction_Category"
    ] = "VALID_SALE"

    # Export categorized transaction audit
    category_summary = (
        df.groupby("Transaction_Category")
        .agg(
            Rows=("Invoice", "size"),
            Revenue=("Revenue", "sum")
        )
        .reset_index()
    )

    category_summary.to_csv(
        OUTPUT_DIR / "transaction_category_summary.csv",
        index=False
    )

    # Keep only valid sales for customer modelling
    sales = df[
        df["Transaction_Category"] == "VALID_SALE"
    ].copy()

    # Remove unusable descriptions only if needed later;
    # retain rows with missing descriptions for now.

    # Customer IDs should be consistent
    sales["Customer ID"] = sales["Customer ID"].astype("int64")

    # Save cleaned transaction dataset
    sales.to_parquet(
        PROCESSED_DIR / "cleaned_sales.parquet",
        index=False
    )

    # Save CSV version for easy inspection
    sales.to_csv(
        PROCESSED_DIR / "cleaned_sales.csv",
        index=False
    )
    for _, r in category_summary.query("Transaction_Category != 'VALID_SALE'").iterrows():
        add_audit("Removed: " + r["Transaction_Category"], r["Rows"], r["Revenue"])
    # Save audit summary
    add_audit(
        "Final valid sales",
        len(sales),
        sales["Revenue"].sum()
    )

    pd.DataFrame(audit).to_csv(
        OUTPUT_DIR / "cleaning_audit.csv",
        index=False
    )

    print("\nCLEANING SUMMARY")
    print("Original rows:", original_rows)
    print("Rows after duplicate removal:", len(df))
    print("Valid sales rows:", len(sales))
    print("Unique customers:", sales["Customer ID"].nunique())
    print("Valid sales revenue:", round(sales["Revenue"].sum(), 2))

    print("\nTransaction categories:")
    print(category_summary.to_string(index=False))

    print("\nCleaning completed successfully!")


if __name__ == "__main__":
    clean_dataset()
