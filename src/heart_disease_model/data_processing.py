"""Data loading, preprocessing, and EDA for Heart Disease UCI dataset."""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"
]

DATA_PATH = Path(__file__).parent.parent.parent / "processed.cleveland.data"


def load_data(path=None):
    """Load and clean the Cleveland heart disease dataset."""
    path = path or DATA_PATH
    df = pd.read_csv(path, header=None, names=COLUMNS, na_values="?")
    df.dropna(inplace=True)
    # Binary target: 0 = no disease, 1 = disease present
    df["target"] = (df["target"] > 0).astype(int)
    return df


def get_feature_target(df):
    """Split dataframe into features and target."""
    X = df.drop("target", axis=1)
    y = df["target"]
    return X, y


def run_eda(df, output_dir=None):
    """Generate EDA visualizations and save to output_dir."""
    output_dir = Path(output_dir or Path(__file__).parent.parent.parent / "notebooks")
    output_dir.mkdir(exist_ok=True)

    # 1. Target distribution
    fig, ax = plt.subplots(figsize=(6, 4))
    df["target"].value_counts().plot(kind="bar", ax=ax, color=["steelblue", "salmon"])
    ax.set_title("Class Distribution")
    ax.set_xticklabels(["No Disease", "Disease"], rotation=0)
    fig.tight_layout()
    fig.savefig(output_dir / "class_distribution.png")
    plt.close()

    # 2. Correlation heatmap
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    ax.set_title("Feature Correlation Heatmap")
    fig.tight_layout()
    fig.savefig(output_dir / "correlation_heatmap.png")
    plt.close()

    # 3. Age distribution by target
    fig, ax = plt.subplots(figsize=(8, 5))
    df.groupby("target")["age"].plot(kind="hist", alpha=0.6, ax=ax, legend=True)
    ax.set_title("Age Distribution by Heart Disease Status")
    ax.set_xlabel("Age")
    fig.tight_layout()
    fig.savefig(output_dir / "age_distribution.png")
    plt.close()

    # 4. Feature histograms
    fig, axes = plt.subplots(4, 4, figsize=(14, 10))
    for i, col in enumerate(df.columns[:14]):
        ax = axes[i // 4, i % 4]
        df[col].hist(ax=ax, bins=20, color="steelblue", edgecolor="white")
        ax.set_title(col, fontsize=9)
    fig.tight_layout()
    fig.savefig(output_dir / "feature_histograms.png")
    plt.close()

    print(f"EDA plots saved to {output_dir}")
    return output_dir


if __name__ == "__main__":
    df = load_data()
    print(f"Dataset shape: {df.shape}")
    print(f"\nClass distribution:\n{df['target'].value_counts()}")
    print(f"\nBasic statistics:\n{df.describe()}")
    run_eda(df)
