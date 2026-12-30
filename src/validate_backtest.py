
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "churn_snapshots.parquet"

TEST_CUTOFFS = [
    pd.Timestamp("2011-06-01"),
    pd.Timestamp("2011-09-01"),
]

CHURN_DAYS = 90


def validate_backtesting():

    print("=" * 65)
    print("BACKTESTING AND DATA LEAKAGE VALIDATION")
    print("=" * 65)

    df = pd.read_parquet(DATA_PATH)

    df["Cutoff_Date"] = pd.to_datetime(df["Cutoff_Date"])
    df["Label_End_Date"] = pd.to_datetime(df["Label_End_Date"])

    for test_cutoff in TEST_CUTOFFS:

        # Test data: customers at the selected prediction date
        test = df[df["Cutoff_Date"] == test_cutoff].copy()

        # Training data must be from earlier dates
        # and all training labels must have matured
        train = df[
            (df["Cutoff_Date"] < test_cutoff) &
            (df["Label_End_Date"] <= test_cutoff)
        ].copy()

        print("\n" + "-" * 65)
        print("TEST CUTOFF:", test_cutoff.date())
        print("-" * 65)

        print("Training snapshots:", len(train))
        print("Training cutoff dates:",
              train["Cutoff_Date"].nunique())

        print("Testing snapshots:", len(test))

        if train.empty or test.empty:
            raise ValueError("Training or testing data is empty!")

        # Leakage checks
        assert (train["Cutoff_Date"] < test_cutoff).all()
        assert (train["Label_End_Date"] <= test_cutoff).all()

        assert (test["Cutoff_Date"] == test_cutoff).all()

        # Verify test labels have a complete 90-day horizon
        assert (
            test["Label_End_Date"] ==
            test_cutoff + pd.Timedelta(days=CHURN_DAYS)
        ).all()

        print("Latest training cutoff:",
              train["Cutoff_Date"].max().date())

        print("Latest training label end:",
              train["Label_End_Date"].max().date())

        print("Test label end:",
              test["Label_End_Date"].max().date())

        print("Training churn rate:",
              f"{train['Churn'].mean():.2%}")

        print("Testing churn rate:",
              f"{test['Churn'].mean():.2%}")

        print("Leakage checks: PASSED")

    print("\n" + "=" * 65)
    print("ALL BACKTESTING CHECKS PASSED!")
    print("=" * 65)


if __name__ == "__main__":
    validate_backtesting()
