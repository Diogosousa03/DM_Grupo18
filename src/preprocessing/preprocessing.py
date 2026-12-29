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
# is exactly this date (checked in 2_DataCleaning, Section 2.3.1). Reference date for days_since_last_visit.
EXTRACTION_DATE = pd.Timestamp("2024-01-01")
PLACEHOLDER_TEXT = ["unknown", "none", "null", "?", "-", "nan", "", "n/a", "na"]

# Feature types of the cleaned dataset (checked at the end of 2_DataCleaning, Section 2.6).
# Each type is treated differently in the next steps (e.g. median vs. mode, scaling vs. encoding).
# The notebooks work on local copies (e.g. metric_features = METRIC_FEATURES.copy()) and add or remove
# features from them, so these lists are never changed and the cells can be run more than once.
ID_COL = ["member_id"]
METRIC_FEATURES = ["age", "n_colleagues_on_account", "plan_days_per_week", "days_since_last_visit",
                   "total_visits", "avg_weekly_visits", "entitled_visits_last_period",
                   "actual_visits_last_period", "meeting_room_hours", "event_space_hours",
                   "guest_passes_issued", "n_renewals", "lifetime_value"]
NON_METRIC_FEATURES = ["gender", "country", "industry", "plan_tier"]
BOOL_FEATURES = ["is_team_account", "uses_meeting_rooms", "uses_event_space", "uses_guest_passes",
                 "uses_print", "uses_mail_handling", "uses_phone_booths", "uses_day_passes",
                 "uses_storage", "uses_bike_locker", "is_open_contract", "invalid_membership_dates"]
DATE_FEATURES = ["membership_start", "membership_end", "last_badge_swipe"]

# Features created in 5_FeatureEngineering (from that notebook on, they are added to the local copies of
# METRIC_FEATURES and NON_METRIC_FEATURES, e.g. metric_features = METRIC_FEATURES + ENGINEERED_METRIC_FEATURES)
ENGINEERED_METRIC_FEATURES = [
    'tenure_months',
    'revenue_per_month',
    'utilization_rate',
    'addon_breadth',
    'meeting_hours_per_visit',
    'event_hours_per_visit',
    'value_per_person',
    'meeting_room_hours_per_month',
    'event_space_hours_per_month',
    'guest_passes_per_month',
]
ENGINEERED_NON_METRIC_FEATURES = ["member_status"]

# Features of each segmentation perspective, chosen in 8_FeatureSelection (Section 8.2). Only the value-based and the
# behavioral features are used in the clustering; the profiling features are only used to describe the clusters
VALUE_FEATURES = ["revenue_per_month", "tenure_months", "n_renewals"]
BEHAVIORAL_FEATURES = ["utilization_rate", "days_since_last_visit", "addon_breadth", "meeting_hours_per_visit",
                       "event_hours_per_visit"]
PROFILING_FEATURES = ["age", "gender", "country", "industry", "is_team_account", "n_colleagues_on_account",
                      "plan_tier", "member_status"]

# The dataset is NOT read when this module is imported: each notebook loads it explicitly,
# with load_data() (raw csv, notebooks 1 and 2) or load_df() (dataset saved by the previous notebook)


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


def cap_at_quantile(values, groups=None, limits=None, q=0.99):
    """
    Winsorizing: replaces the values above the q quantile by that quantile, so that no member is removed.
    Used in 4_OutliersTreatment (Section 4.3), in add_engineered_features (revenue_per_month, Section 5.1)
    and in 5_FeatureEngineering (the other 6 ratios, Section 5.1).

    Parameters:
        values -> numeric Series
        groups -> Series with the group of each row, to use one limit per group (default: one limit for all the rows)
        limits -> limits already computed, e.g. on the main dataset, to apply them to other members
                  (default: computed from values)
        q      -> quantile used as the limit

    Returns:
        capped -> Series with the capped values
        limits -> limit used (a number, or a Series with one limit per group)
    """
    if limits is None:
        limits = values.quantile(q) if groups is None else values.groupby(groups).quantile(q)
    upper = limits if groups is None else groups.map(limits)
    return values.clip(upper=upper), limits


DORMANT_DAYS = 90

def add_engineered_features(df, extraction_date=EXTRACTION_DATE, dormant_days=DORMANT_DAYS, ref_stats=None):
    """
    Creates the 11 engineered features (10 numerical + member_status).
    If ref_stats=None, calculates the reference values in the df itself (main dataset).
    To apply to df_out, pass the ref_stats returned by the call to the main df.
    """
    df = df.copy()

    # 1. tenure_months
    end_date = df['membership_end'].fillna(extraction_date)
    df['tenure_months'] = (end_date - df['membership_start']).dt.days / 30.4375

    invalid_dates = df['invalid_membership_dates']
    weeks_from_visits = df['total_visits'] / df['avg_weekly_visits'].replace(0, np.nan)
    tenure_from_visits = weeks_from_visits * 7 / 30.4375

    valid = ~invalid_dates & (df['tenure_months'] > 0)

    if ref_stats is None:
        max_tenure = df.loc[valid, 'tenure_months'].max()
    else:
        max_tenure = ref_stats['max_tenure']

    df.loc[invalid_dates, 'tenure_months'] = tenure_from_visits[invalid_dates].clip(upper=max_tenure)

    # 2. revenue_per_month (and monthly use of the services, divided by tenure_months)
    tenure_safe = df['tenure_months'].replace(0, np.nan)
    df['revenue_per_month'] = df['lifetime_value'] / tenure_safe

    df['meeting_room_hours_per_month'] = df['meeting_room_hours'] / tenure_safe
    df['event_space_hours_per_month'] = df['event_space_hours'] / tenure_safe
    df['guest_passes_per_month'] = df['guest_passes_issued'] / tenure_safe

    if ref_stats is None:
        valid_mask = ~invalid_dates & (df['tenure_months'] > 0)
        valid_rev = df.loc[valid_mask, 'revenue_per_month']
        valid_plans = df.loc[valid_mask, 'plan_tier']

        # Median and upper limit (p99) of each plan_tier, on the contracts with valid dates
        plan_median_rev = valid_rev.groupby(valid_plans).median()
        _, plan_p99_rev = cap_at_quantile(valid_rev, valid_plans)

        ref_stats = {
            'max_tenure': max_tenure,
            'plan_median_rev': plan_median_rev,
            'plan_p99_rev': plan_p99_rev,
            'valid_rev_min': valid_rev.min(),
            'valid_rev_max': valid_rev.max(),
        }
    else:
        plan_median_rev = ref_stats['plan_median_rev']
        plan_p99_rev = ref_stats['plan_p99_rev']

    # Valid dates: values above the p99 of the plan are capped at the p99 (winsorizing, as in Section 4.3)
    # Invalid dates: tenure_months is estimated, so the value is replaced by the median of the plan
    df['revenue_per_month'], _ = cap_at_quantile(df['revenue_per_month'], df['plan_tier'], limits=plan_p99_rev)
    df.loc[invalid_dates, 'revenue_per_month'] = df.loc[invalid_dates, 'plan_tier'].map(plan_median_rev)

    # 3. utilization_rate
    entitled_safe = df['entitled_visits_last_period'].replace(0, np.nan)
    df['utilization_rate'] = df['actual_visits_last_period'] / entitled_safe

    # 4. addon_breadth
    uses_cols = [col for col in df.columns if col.startswith('uses_')]
    df['addon_breadth'] = df[uses_cols].sum(axis=1)

    # 5. meeting_hours_per_visit & event_hours_per_visit
    visits_safe = df['total_visits'].replace(0, np.nan)
    df['meeting_hours_per_visit'] = df['meeting_room_hours'] / visits_safe
    df['event_hours_per_visit'] = df['event_space_hours'] / visits_safe

    # 6. member_status
    is_open = df['is_open_contract']
    df['member_status'] = np.select(
        [
            is_open & (df['days_since_last_visit'] <= dormant_days),
            is_open & (df['days_since_last_visit'] > dormant_days),
        ],
        ['Active', 'Dormant'],
        default='Lost'
    )

    # 7. value_per_person
    df['value_per_person'] = df['lifetime_value'] / (df['n_colleagues_on_account'] + 1)

    return df, ref_stats