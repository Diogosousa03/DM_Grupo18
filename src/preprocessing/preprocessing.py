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


# Cleaning parameters (decided in the EDA)
MIN_AGE, MAX_AGE = 18, 100
OPEN_END_DATE = pd.Timestamp("1970-01-01")  # placeholder for contracts that have not ended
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
