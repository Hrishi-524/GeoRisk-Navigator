"""
feature_engineering.py — Build model-ready features from merged STATS19 data.

Parses time/date columns, engineers time-based features, encodes categoricals.
Output: data/features.csv
"""

import argparse
import os
import pandas as pd
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_INPUT  = os.path.join(ROOT, "data", "merged.csv")
DEFAULT_OUTPUT = os.path.join(ROOT, "data", "features.csv")


# ──────────────────── feature definitions ────────────────────
FEATURE_COLUMNS = [
    # Road static
    "Road_Type", "Speed_limit",
    "Junction_Detail", "Junction_Control",
    "Urban_or_Rural_Area",
    "Pedestrian_Crossing-Physical_Facilities",
    # Conditions
    "Light_Conditions", "Weather_Conditions", "Road_Surface_Conditions",
    # Time
    "hour", "day_of_week", "month",
    "is_rush_hour", "is_weekend", "is_dark",
    # Aggregated
    "total_casualties", "pedestrian_involved",
    "num_vehicles", "motorcycle_involved", "hgv_involved", "any_skidding",
]

TARGET = "Accident_Severity"


def engineer_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Parse Time/Date strings and create derived features."""
    # Parse hour from Time column (format: "HH:MM")
    if "Time" in df.columns:
        df["hour"] = pd.to_datetime(df["Time"], format="%H:%M", errors="coerce").dt.hour
        df["hour"] = df["hour"].fillna(12).astype(int)  # default noon if missing
    else:
        df["hour"] = 12

    # Parse month from Date column (format: "DD-MM-YYYY" or "DD/MM/YYYY")
    if "Date" in df.columns:
        date_parsed = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
        df["month"] = date_parsed.dt.month.fillna(6).astype(int)
    else:
        df["month"] = 6

    # Day of week — already present in dataset (1=Sunday ... 7=Saturday)
    if "Day_of_Week" in df.columns:
        df["day_of_week"] = df["Day_of_Week"].astype(int)
    else:
        df["day_of_week"] = 3

    # Engineered boolean features
    df["is_rush_hour"] = df["hour"].apply(
        lambda h: 1 if (7 <= h <= 9) or (16 <= h <= 19) else 0
    ).astype(int)

    df["is_weekend"] = df["day_of_week"].apply(
        lambda d: 1 if d in [1, 7] else 0  # 1=Sunday, 7=Saturday
    ).astype(int)

    df["is_dark"] = df["hour"].apply(
        lambda h: 1 if h < 6 or h >= 19 else 0
    ).astype(int)

    return df


def encode_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure all feature columns are numeric."""
    for col in FEATURE_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(-1).astype(int)
    return df


def main():
    parser = argparse.ArgumentParser(description="Feature engineering for STATS19")
    parser.add_argument("--input",  default=DEFAULT_INPUT)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    print("=" * 60)
    print("Feature Engineering Pipeline")
    print("=" * 60)

    print(f"  Loading merged data from {args.input} ...")
    df = pd.read_csv(args.input, low_memory=False)
    print(f"  Loaded: {len(df):,} rows")

    # Engineer time features
    df = engineer_time_features(df)
    print("  ✓ Time features engineered")

    # Encode everything to numeric
    df = encode_columns(df)
    print("  ✓ Columns encoded")

    # Keep only what the model needs
    keep = FEATURE_COLUMNS + [TARGET]
    keep = [c for c in keep if c in df.columns]
    df = df[keep]

    # Drop rows where target is missing
    df = df.dropna(subset=[TARGET])
    df[TARGET] = df[TARGET].astype(int)

    # Final cleanup — drop any remaining all-NaN rows
    df = df.dropna(how="all")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"\n✅ Saved feature dataset → {args.output}")
    print(f"   Shape: {df.shape}")
    print(f"   Features: {FEATURE_COLUMNS}")
    print(f"   Target distribution:\n{df[TARGET].value_counts().sort_index().to_string()}")


if __name__ == "__main__":
    main()
