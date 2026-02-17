"""
preprocess.py — Merge UK STATS19 tables and prepare for feature engineering.

Joins AccidentsBig.csv, CasualtiesBig.csv, VehiclesBig.csv on Accident_Index.
Aggregates casualty + vehicle info per accident. Handles nulls.
Output: data/merged.csv
"""

import argparse
import os
import sys
import pandas as pd
import numpy as np

# ──────────────────────────── paths ────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_ACCIDENTS  = os.path.join(ROOT, "AccidentsBig.csv")
DEFAULT_CASUALTIES = os.path.join(ROOT, "CasualtiesBig.csv")
DEFAULT_VEHICLES   = os.path.join(ROOT, "VehiclesBig.csv")
DEFAULT_OUTPUT     = os.path.join(ROOT, "data", "merged.csv")


def load_accidents(path: str) -> pd.DataFrame:
    """Load and clean the accidents table."""
    print(f"  Loading accidents from {path} ...")
    df = pd.read_csv(path, low_memory=False)
    # Standardise column names (strip BOM + whitespace)
    df.columns = df.columns.str.strip().str.strip("\ufeff")

    # Keep relevant columns
    keep = [
        "Accident_Index", "longitude", "latitude",
        "Accident_Severity", "Number_of_Vehicles", "Number_of_Casualties",
        "Day_of_Week", "Time", "Date",
        "Road_Type", "Speed_limit",
        "Junction_Detail", "Junction_Control",
        "Pedestrian_Crossing-Human_Control",
        "Pedestrian_Crossing-Physical_Facilities",
        "Light_Conditions", "Weather_Conditions",
        "Road_Surface_Conditions",
        "Special_Conditions_at_Site", "Carriageway_Hazards",
        "Urban_or_Rural_Area",
    ]
    # Only keep columns that actually exist in the file
    keep = [c for c in keep if c in df.columns]
    df = df[keep]

    # Drop rows without valid coordinates
    df = df.dropna(subset=["latitude", "longitude"])
    # Ensure coords are numeric
    df["latitude"]  = pd.to_numeric(df["latitude"],  errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df = df.dropna(subset=["latitude", "longitude"])

    print(f"  Accidents loaded: {len(df):,} rows")
    return df


def aggregate_casualties(path: str) -> pd.DataFrame:
    """Aggregate casualties table → per-accident features."""
    print(f"  Loading casualties from {path} ...")
    df = pd.read_csv(path, low_memory=False)
    df.columns = df.columns.str.strip().str.strip("\ufeff")

    agg = df.groupby("Accident_Index").agg(
        total_casualties=("Casualty_Reference", "count"),
        pedestrian_involved=("Casualty_Type", lambda x: int((x == 0).any())),  # 0 = pedestrian
    ).reset_index()
    print(f"  Casualties aggregated: {len(agg):,} accidents")
    return agg


def aggregate_vehicles(path: str) -> pd.DataFrame:
    """Aggregate vehicles table → per-accident features."""
    print(f"  Loading vehicles from {path} ...")
    df = pd.read_csv(path, low_memory=False)
    df.columns = df.columns.str.strip().str.strip("\ufeff")

    agg = df.groupby("Accident_Index").agg(
        num_vehicles=("Vehicle_Reference", "count"),
        motorcycle_involved=("Vehicle_Type", lambda x: int(x.isin([2, 3, 4, 5, 23, 97]).any())),
        hgv_involved=("Vehicle_Type", lambda x: int(x.isin([19, 20, 21, 98]).any())),
        any_skidding=("Skidding_and_Overturning", lambda x: int((x > 0).any())),
    ).reset_index()
    print(f"  Vehicles aggregated: {len(agg):,} accidents")
    return agg


def merge_tables(accidents: pd.DataFrame,
                 casualties: pd.DataFrame,
                 vehicles: pd.DataFrame) -> pd.DataFrame:
    """Join all three tables on Accident_Index."""
    print("  Merging tables ...")
    merged = accidents.merge(casualties, on="Accident_Index", how="left")
    merged = merged.merge(vehicles, on="Accident_Index", how="left")

    # Fill NaN aggregated columns with 0
    fill_cols = [
        "total_casualties", "pedestrian_involved",
        "num_vehicles", "motorcycle_involved", "hgv_involved", "any_skidding",
    ]
    for col in fill_cols:
        if col in merged.columns:
            merged[col] = merged[col].fillna(0).astype(int)

    # Fill remaining numeric NaNs with -1 (sentinel for missing)
    numeric_cols = merged.select_dtypes(include=[np.number]).columns
    merged[numeric_cols] = merged[numeric_cols].fillna(-1)

    print(f"  Merged dataset: {len(merged):,} rows × {len(merged.columns)} cols")
    return merged


def main():
    parser = argparse.ArgumentParser(description="Preprocess STATS19 data")
    parser.add_argument("--accidents",  default=DEFAULT_ACCIDENTS)
    parser.add_argument("--casualties", default=DEFAULT_CASUALTIES)
    parser.add_argument("--vehicles",   default=DEFAULT_VEHICLES)
    parser.add_argument("--output",     default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    print("=" * 60)
    print("STATS19 Preprocessing Pipeline")
    print("=" * 60)

    accidents  = load_accidents(args.accidents)
    casualties = aggregate_casualties(args.casualties)
    vehicles   = aggregate_vehicles(args.vehicles)
    merged     = merge_tables(accidents, casualties, vehicles)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    merged.to_csv(args.output, index=False)
    print(f"\n✅ Saved merged dataset → {args.output}")
    print(f"   Shape: {merged.shape}")
    print(f"   Severity distribution:\n{merged['Accident_Severity'].value_counts().sort_index().to_string()}")


if __name__ == "__main__":
    main()
