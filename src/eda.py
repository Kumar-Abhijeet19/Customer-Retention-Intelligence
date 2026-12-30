
from pathlib import Path
import pandas as pd

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "raw" / "online_retail_II.xlsx"
OUTPUT_DIR = BASE_DIR / "data" / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def perform_eda():

    print("=" * 60)
    print("CUSTOMER RETENTION PROJECT - EDA")
    print("=" * 60)

    # Load both Excel sheets
    sheets = pd.read_excel(DATA_PATH, sheet_name=None)
    df = pd.concat(sheets.values(), ignore_index=True)

    # Standardize column names
    df.columns = df.columns.str.strip()

    # Create revenue column
    df["Revenue"] = df["Quantity"] * df["Price"]

    # Identify cancelled invoices
    df["Invoice"] = df["Invoice"].astype(str).str.strip()
    df["Is_Cancelled"] = (
        df["Invoice"].str.upper().str.startswith("C")
    )

    # ------------------------------------------------
    # 1. BASIC DATA INFORMATION
    # ------------------------------------------------

    print("\n1. BASIC INFORMATION")

    print("Total rows:", len(df))
    print("Total columns:", len(df.columns))
    print("Unique customers:", df["Customer ID"].nunique())
    print("Unique invoices:", df["Invoice"].nunique())
    print("Unique countries:", df["Country"].nunique())

    print("Date range:")
    print("Start:", df["InvoiceDate"].min())
    print("End:", df["InvoiceDate"].max())

    # ------------------------------------------------
    # 2. MISSING VALUES
    # ------------------------------------------------

    print("\n2. MISSING VALUES")

    missing = df.isnull().sum()

    print(missing)

    # ------------------------------------------------
    # 3. CANCELLED TRANSACTIONS
    # ------------------------------------------------

    print("\n3. CANCELLED TRANSACTIONS")

    cancelled = df[df["Is_Cancelled"]]

    print("Cancelled rows:", len(cancelled))
    print("Cancelled invoices:", cancelled["Invoice"].nunique())

    # ------------------------------------------------
    # 4. NEGATIVE AND ZERO VALUES
    # ------------------------------------------------

    print("\n4. INVALID / UNUSUAL VALUES")

    print(
        "Negative quantity rows:",
        (df["Quantity"] < 0).sum()
    )

    print(
        "Zero quantity rows:",
        (df["Quantity"] == 0).sum()
    )

    print(
        "Negative price rows:",
        (df["Price"] < 0).sum()
    )

    print(
        "Zero price rows:",
        (df["Price"] == 0).sum()
    )

    # ------------------------------------------------
    # 5. REVENUE ANALYSIS
    # ------------------------------------------------

    print("\n5. REVENUE ANALYSIS")

    raw_net_revenue = df["Revenue"].sum()

    valid_sales = df[
        (~df["Is_Cancelled"]) &
        (df["Quantity"] > 0) &
        (df["Price"] > 0)
    ].copy()

    positive_sales_revenue = valid_sales["Revenue"].sum()

    print("Raw net revenue:", round(raw_net_revenue, 2))
    print(
        "Positive non-cancelled sales revenue:",
        round(positive_sales_revenue, 2)
    )

    print("Valid sales rows:", len(valid_sales))

    # ------------------------------------------------
    # 6. COUNTRY-WISE REVENUE
    # ------------------------------------------------

    print("\n6. TOP 10 COUNTRIES BY REVENUE")

    country_revenue = (
        valid_sales.groupby("Country")["Revenue"]
        .sum()
        .sort_values(ascending=False)
        .reset_index()
    )

    print(country_revenue.head(10).to_string(index=False))

    country_revenue.to_csv(
        OUTPUT_DIR / "country_revenue.csv",
        index=False
    )

    # ------------------------------------------------
    # 7. MONTHLY REVENUE AND SEASONALITY
    # ------------------------------------------------

    print("\n7. MONTHLY REVENUE")

    valid_sales["YearMonth"] = (
        valid_sales["InvoiceDate"].dt.to_period("M").astype(str)
    )

    monthly_revenue = (
        valid_sales.groupby("YearMonth")["Revenue"]
        .sum()
        .reset_index()
    )

    print(monthly_revenue.to_string(index=False))

    monthly_revenue.to_csv(
        OUTPUT_DIR / "monthly_revenue.csv",
        index=False
    )

    # Q4 analysis
    valid_sales["Month"] = valid_sales["InvoiceDate"].dt.month
    valid_sales["Quarter"] = valid_sales["InvoiceDate"].dt.quarter

    quarterly_revenue = (
        valid_sales.groupby("Quarter")["Revenue"]
        .sum()
        .reset_index()
    )

    print("\nQuarterly revenue:")
    print(quarterly_revenue.to_string(index=False))

    # ------------------------------------------------
    # 8. CUSTOMER ANALYSIS
    # ------------------------------------------------

    print("\n8. TOP 10 CUSTOMERS BY SPENDING")

    customer_summary = (
        valid_sales.dropna(subset=["Customer ID"])
        .groupby("Customer ID")
        .agg(
            Total_Spend=("Revenue", "sum"),
            Total_Quantity=("Quantity", "sum"),
            Invoice_Count=("Invoice", "nunique")
        )
        .sort_values("Total_Spend", ascending=False)
        .reset_index()
    )

    print(customer_summary.head(10).to_string(index=False))

    customer_summary.to_csv(
        OUTPUT_DIR / "customer_summary.csv",
        index=False
    )

    # ------------------------------------------------
    # 9. DUPLICATE ANALYSIS
    # ------------------------------------------------

    print("\n9. DETAILED DATA QUALITY AUDIT")

    # 1. Exact duplicate analysis
    duplicate_rows = df[df.duplicated(keep=False)]

    print("\nExact duplicate rows:", df.duplicated().sum())
    print("Rows involved in duplicate groups:", len(duplicate_rows))

    # 2. Missing Customer ID revenue
    missing_id = df[df["Customer ID"].isna()]

    print("\nMissing Customer ID analysis:")
    print("Rows:", len(missing_id))
    print("Revenue:", round(missing_id["Revenue"].sum(), 2))

    # 3. Negative quantity analysis
    negative_qty = df[df["Quantity"] < 0]

    print("\nNegative quantity analysis:")
    print("Total rows:", len(negative_qty))
    print("Cancelled invoice rows:",
          negative_qty["Is_Cancelled"].sum())
    print("Other negative quantity rows:",
          (~negative_qty["Is_Cancelled"]).sum())

    # 4. Zero and negative price analysis
    print("\nPrice analysis:")
    print("Zero price rows:", (df["Price"] == 0).sum())
    print("Negative price rows:", (df["Price"] < 0).sum())

    # 5. Quarterly revenue by year
    valid_sales["Year"] = valid_sales["InvoiceDate"].dt.year
    valid_sales["Quarter"] = valid_sales["InvoiceDate"].dt.quarter

    yearly_quarterly = (
        valid_sales
        .groupby(["Year", "Quarter"])["Revenue"]
        .sum()
        .reset_index()
    )

    print("\nYear-wise quarterly revenue:")
    print(yearly_quarterly.to_string(index=False))

    yearly_quarterly.to_csv(
        OUTPUT_DIR / "yearly_quarterly_revenue.csv",
        index=False
    )

    print("\nDETAILED DATA QUALITY AUDIT COMPLETED!")
    
if __name__ == "__main__":
    perform_eda()
