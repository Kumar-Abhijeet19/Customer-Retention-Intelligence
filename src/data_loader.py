
from pathlib import Path
import pandas as pd

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset location
DATA_PATH = BASE_DIR / "data" / "raw" / "online_retail_II.xlsx"

def load_dataset():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    print("Loading Online Retail II dataset...")

    # Load both Excel sheets
    sheets = pd.read_excel(
        DATA_PATH,
        sheet_name=None
    )

    print("\nAvailable sheets:")

    for sheet_name, data in sheets.items():
        print(sheet_name, data.shape)

    # Combine sheets
    df = pd.concat(
        sheets.values(),
        ignore_index=True
    )

    print("\nDataset loaded successfully!")
    print("Dataset shape:", df.shape)

    print("\nFirst five rows:")
    print(df.head())

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nMissing values:")
    print(df.isnull().sum())

    return df


if __name__ == "__main__":
    df = load_dataset()
