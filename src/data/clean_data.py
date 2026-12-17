
import pandas as pd
from pathlib import Path

RAW_PATH = Path("data/raw/customer_churn.csv")
PROCESSED_PATH = Path("data/processed/customer_churn_clean.csv")


def clean_dataset():

    print("Loading raw dataset...")

    df = pd.read_csv(RAW_PATH)

    print("Original shape:", df.shape)

    # Check duplicates before removing customerID
    print("Original duplicate rows:", df.duplicated().sum())

    # Convert TotalCharges to numeric
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"].astype(str).str.strip(),
        errors="coerce"
    )

    print("\nMissing values before cleaning:")
    print(df.isnull().sum())

    # Remove records with missing TotalCharges
    df = df.dropna(subset=["TotalCharges"])

    # Remove customer identifier
    df = df.drop(columns=["customerID"])

    # Save cleaned dataset
    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_PATH, index=False)

    print("\nCleaning completed!")
    print("Final shape:", df.shape)
    print("Saved to:", PROCESSED_PATH)

    print("\nRemaining missing values:", df.isnull().sum().sum())


if __name__ == "__main__":
    clean_dataset()
