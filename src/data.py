"""Load and clean the IBM Telco Customer Churn dataset."""
import pandas as pd

TARGET = "Churn"


def load(path: str = "data/telco_churn.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    # TotalCharges is text and is blank for 11 customers with tenure 0: they have not been billed yet.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    df[TARGET] = (df[TARGET] == "Yes").astype(int)
    return df.drop(columns=["customerID"])


def split_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    numeric = ["tenure", "MonthlyCharges", "TotalCharges"]
    categorical = [c for c in df.columns if c not in numeric + [TARGET]]
    return numeric, categorical
