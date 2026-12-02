import re
from difflib import get_close_matches

import numpy as np
import pandas as pd


# Aliases used by standardize() (abbreviations and alternative spellings)
GENDER_ALIASES = {"f": "female", "fem": "female", "woman": "female", "w": "female",
                  "m": "male", "man": "male",
                  "o": "other", "x": "other", "non binary": "other", "nonbinary": "other", "nb": "other"}

COUNTRY_ALIASES = {
    "pt": "portugal", "prt": "portugal", "portucal": "portugal", "portugual": "portugal",
    "de": "germany", "deu": "germany", "ger": "germany", "deutschland": "germany",
    "es": "spain", "esp": "spain", "espana": "spain", "españa": "spain",
    "fr": "france", "fra": "france",
    "uk": "united kingdom", "gb": "united kingdom", "gbr": "united kingdom", "england": "united kingdom",
    "great britain": "united kingdom",
    "us": "united states", "usa": "united states", "united states of america": "united states",
    "nl": "netherlands", "nld": "netherlands", "holland": "netherlands", "the netherlands": "netherlands",
    "it": "italy", "ita": "italy", "br": "brazil", "bra": "brazil", "brasil": "brazil",
    "ie": "ireland", "irl": "ireland", "be": "belgium", "ch": "switzerland", "se": "sweden",
    "pl": "poland", "at": "austria", "dk": "denmark", "fi": "finland", "ca": "canada",
    "au": "australia", "cn": "china", "mx": "mexico", "lu": "luxembourg", "gr": "greece",
    "ro": "romania", "cz": "czech republic", "czechia": "czech republic", "u.k.": "united kingdom",
}

INDUSTRY_ALIASES = {"it": "information technology", "tech": "information technology",
                    "marketing/pr": "marketing & pr"}

# plan_tier (keyword based, names follow the project guidelines)
PLAN_KEYWORDS = [("ded", "dedicated_desk"), ("hot", "hot_desk"), ("flex", "flex"),
                 ("full", "full_time"), ("priv", "private_office")]


def parse_amount(value):
    """Convert strings such as '1,234.50', '1.234,50 EUR' or '4477.97' to float (NaN if not possible)."""
    if pd.isna(value):
        return np.nan
    s = re.sub(r"[^\d,.\-]", "", str(value).strip())      # drop currency symbols, letters and spaces
    if s in ("", "-", ".", ","):
        return np.nan
    if "," in s and "." in s:
        # the separator that appears last is the decimal one
        s = s.replace(".", "").replace(",", ".") if s.rfind(",") > s.rfind(".") else s.replace(",", "")
    elif "," in s:
        # a comma followed by exactly 3 digits is a thousands separator, otherwise it is the decimal separator
        s = s.replace(",", "") if re.fullmatch(r"-?\d{1,3}(,\d{3})+", s) else s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return np.nan


def basic_clean(series):
    """Step 1: remove extra spaces, convert to lower case and unify underscores/multiple spaces."""
    return series.str.strip().str.lower().str.replace(r"[_\s]+", " ", regex=True)


def standardize(series, aliases, min_count=50, cutoff=0.85, canonical=None):
    """Step 2: map aliases (abbreviations) and then typos to the most frequent labels of the column.

    A label is only merged with a reference label (the frequent ones, or the `canonical` list when given)
    if the two strings are very similar (difflib ratio >= cutoff). The mapping is returned so that it can be reviewed.
    """
    s = basic_clean(series)
    s = s.map(lambda v: aliases.get(v, v) if pd.notna(v) else v)
    counts = s.value_counts()
    frequent = canonical if canonical is not None else counts[counts >= min_count].index.tolist()
    typo_map = {}
    for label in counts.index:
        if label in frequent or len(label) <= 3:
            continue
        match = get_close_matches(label, frequent, n=1, cutoff=cutoff)
        if match:
            typo_map[label] = match[0]
    return s.replace(typo_map), typo_map


def standardize_plan(series):
    """Map the plan_tier labels to the 5 tiers of the project guidelines (keyword based, then fuzzy match)."""
    s = basic_clean(series)
    out = pd.Series(np.nan, index=s.index, dtype=object)
    for keyword, label in PLAN_KEYWORDS:
        out[s.str.contains(keyword, na=False) & out.isna()] = label
    # labels that match no keyword: try a fuzzy match with the 5 tiers (typos); otherwise keep them for review
    canonical = [label for _, label in PLAN_KEYWORDS]
    leftover = s.where(out.isna() & s.notna())
    fuzzy = leftover.map(lambda v: (get_close_matches(v.replace(" ", "_"), canonical, n=1, cutoff=0.7) or [v])[0]
                         if pd.notna(v) else v)
    return out.fillna(fuzzy)