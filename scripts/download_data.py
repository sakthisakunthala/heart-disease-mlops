"""Download Heart Disease UCI dataset."""
from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)
OUT = RAW_DIR / "heart_disease_uci.csv"

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"

COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"
]


def download():
    df = pd.read_csv(URL, header=None, names=COLUMNS, na_values="?")
    df.dropna(inplace=True)
    df["target"] = (df["target"] > 0).astype(int)
    df.to_csv(OUT, index=False)
    print(f"Downloaded dataset to {OUT} ({len(df)} rows)")


if __name__ == "__main__":
    download()
