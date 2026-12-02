import re
import warnings
from difflib import get_close_matches
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

pd.set_option("display.max_columns", 50)
warnings.filterwarnings("ignore", category=FutureWarning)
plt.style.use("seaborn-v0_8-whitegrid")

# Path to the dataset, built from the location of this file (works from any notebook folder)
DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "acdc_dataset.csv"

# Intermediate datasets: each notebook saves its df at the end (save_df) and the next notebook loads it (load_df)
INTERIM_DIR = DATA_PATH.parent / "interim"


# Cleaning parameters (decided in the EDA)
MIN_AGE, MAX_AGE = 18, 100
OPEN_END_DATE = pd.Timestamp("1970-01-01")  # placeholder for contracts that have not ended
# Date the dataset was extracted: for 92% of the open-ended contracts, last_badge_swipe + days_since_last_visit
# is exactly this date (checked in 2_DataCleaning, Section 2.4). Reference date for days_since_last_visit.
EXTRACTION_DATE = pd.Timestamp("2024-01-01")
PLACEHOLDER_TEXT = ["unknown", "none", "null", "?", "-", "nan", "", "n/a", "na"]

df_raw = pd.read_csv(DATA_PATH, sep=";")   # untouched copy, kept for before/after comparisons
df = df_raw.copy()

print("Raw dataset shape (rows, columns):", df_raw.shape)


def load_data(path=DATA_PATH):
    """
    Loads the ACDC dataset.

    Parameters:
        path -> path to the csv file (default: data/acdc_dataset.csv)

    Returns:
        df_raw -> original dataset (not changed)
        df     -> working copy of the dataset
    """
    df_raw = pd.read_csv(path, sep=";")
    df = df_raw.copy()
    return df_raw, df


def save_df(data, name):
    """
    Saves a DataFrame in data/interim/<name>.pkl, so that the next notebook can load it with load_df.
    Pickle is used instead of csv because it keeps the data types (dates, booleans, ...).

    Parameters:
        data -> DataFrame to save (usually df at the end of the notebook)
        name -> file name without extension; by convention, the name of the notebook (e.g. "2_DataCleaning")
    """
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    data.to_pickle(INTERIM_DIR / f"{name}.pkl")
    print(f"Saved data/interim/{name}.pkl: {data.shape[0]} rows, {data.shape[1]} columns")


def load_df(name):
    """
    Loads a DataFrame saved with save_df at the end of a previous notebook.

    Parameters:
        name -> file name without extension (e.g. "2_DataCleaning")

    Returns:
        The saved DataFrame.
    """
    path = INTERIM_DIR / f"{name}.pkl"
    if not path.exists():
        raise FileNotFoundError(f"data/interim/{name}.pkl does not exist: "
                                "run the previous notebooks first, in order and until the end.")
    data = pd.read_pickle(path)
    print(f"Loaded data/interim/{name}.pkl: {data.shape[0]} rows, {data.shape[1]} columns")
    return data
