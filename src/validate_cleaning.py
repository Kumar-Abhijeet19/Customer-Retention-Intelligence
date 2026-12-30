
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

PARQUET_PATH = (
    BASE_DIR / "data" / "processed" / "cleaned_sales.parquet"
)

CSV_PATH = (
    BASE_DIR / "data" / "processed" / "cleaned_sales.csv"
)

print("=" * 60)
print("CLEANED DATA VALIDATION")
print("=" * 60)

# Check files
print("\n1. FILE CHECK")

print("Parquet exists:", PARQUET_PATH.exists())
print("CSV exists:", CSV_PATH.exists())

if not PARQUET_PATH.exists():
    raise FileNotFoundError("Cleaned Parquet file not found")

# Load cleaned dataset
df = pd.read_parquet(PARQUET_PATH)

print("\n2. DATASET INFORMATION")
print("Shape:", df.shape)
print("Unique customers:", df["Customer ID"].nunique())
print("Unique invoices:", df["Invoice"].nunique())

print("\n3. DATA QUALITY CHECKS")

print("Missing Customer IDs:", df["Customer ID"].isna().sum())
print("Negative quantities:", (df["Quantity"] < 0).sum())
print("Zero quantities:", (df["Quantity"] == 0).sum())
print("Zero prices:", (df["Price"] == 0).sum())
print("Negative prices:", (df["Price"] < 0).sum())
print("Cancelled invoices:",
      df["Invoice"].str.upper().str.startswith("C").sum())

print("\n4. REVENUE CHECK")
print("Total revenue:", round(df["Revenue"].sum(), 2))

print("\n5. DUPLICATE CHECK")
print("Duplicate rows:", df.duplicated(
    subset=[
        "Invoice", "StockCode", "Description",
        "Quantity", "InvoiceDate", "Price",
        "Customer ID", "Country"
    ]
).sum())

print("\nVALIDATION COMPLETED!")
