
import pandas as pd

DATA_PATH = "data/raw/customer_churn.csv"

def inspect_dataset():
    df = pd.read_csv(DATA_PATH)

    print("\n===== DATASET OVERVIEW =====")
    print("Shape:", df.shape)

    print("\n===== FIRST 5 ROWS =====")
    print(df.head())

    print("\n===== DATA TYPES =====")
    print(df.dtypes)

    print("\n===== MISSING VALUES =====")
    print(df.isnull().sum())

    print("\n===== CHURN DISTRIBUTION =====")
    print(df["Churn"].value_counts())

    print("\n===== DUPLICATES =====")
    print(df.duplicated().sum())


if __name__ == "__main__":
    inspect_dataset()
