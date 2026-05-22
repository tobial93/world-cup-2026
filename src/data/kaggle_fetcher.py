"""
Fetches historical international football results from Kaggle.
Dataset: https://www.kaggle.com/datasets/martj42/international-football-results-from-1872-to-2017
"""

import os
import zipfile
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

RAW_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
KAGGLE_DATASET = "martj42/international-football-results-from-1872-to-2017"


def download_kaggle_dataset():
    """Downloads the historical football results dataset from Kaggle."""
    import kaggle

    print(f"Downloading dataset: {KAGGLE_DATASET}")
    kaggle.api.authenticate()
    kaggle.api.dataset_download_files(
        KAGGLE_DATASET,
        path=RAW_DATA_DIR,
        unzip=True,
        quiet=False,
    )
    print(f"Dataset saved to: {RAW_DATA_DIR}")


def load_results() -> pd.DataFrame:
    """Loads historical match results into a DataFrame."""
    filepath = RAW_DATA_DIR / "results.csv"

    if not filepath.exists():
        raise FileNotFoundError(
            f"results.csv not found. Run download_kaggle_dataset() first."
        )

    df = pd.read_csv(filepath, parse_dates=["date"])
    print(f"Loaded {len(df):,} matches from {df['date'].min().year} to {df['date'].max().year}")
    return df


def filter_recent_matches(df: pd.DataFrame, years: int = 10) -> pd.DataFrame:
    """Keeps only matches from the last N years to focus on current team strength."""
    cutoff = pd.Timestamp.now() - pd.DateOffset(years=years)
    filtered = df[df["date"] >= cutoff].copy()
    print(f"Filtered to {len(filtered):,} matches from the last {years} years")
    return filtered


if __name__ == "__main__":
    download_kaggle_dataset()
    df = load_results()
    print(df.head())
