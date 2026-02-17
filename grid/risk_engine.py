"""
risk_engine.py — Combine static grid + dynamic features → risk predictions.

Loads the trained model, broadcasts dynamic features across the static grid,
runs predict_proba, and returns GeoJSON with risk scores. Implements caching.
"""

import argparse
import os
import sys
import time
from datetime import datetime
from typing import Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from utils.geo_utils import find_nearest_cell, to_geojson
from grid.dynamic_features import (
    get_dynamic_features,
    get_interpolated_weather_samples,
    get_interpolated_features,
)
from utils.traffic_utils import get_traffic_factor

DEFAULT_MODEL = os.path.join(ROOT, "models", "road_risk_model.pkl")
DEFAULT_GRID  = os.path.join(ROOT, "grid", "static_grid.parquet")
CACHE_TTL     = int(os.getenv("CACHE_TTL_SECONDS", "3600"))

# ──────────────── Column Mapping ────────────────
# Static grid columns → model feature names
COLUMN_MAP = {
    "road_type": "Road_Type",
    "speed_limit": "Speed_limit",
    "junction_detail": "Junction_Detail",
    "junction_control": "Junction_Control",
    "urban_or_rural": "Urban_or_Rural_Area",
    "pedestrian_crossing": "Pedestrian_Crossing-Physical_Facilities",
}

# ──────────────── Cache ────────────────
_cache = {
    "geojson": None,
    "computed_at": None,
    "weather_condition": None,
    "dynamic_features": None,
}


def _risk_level(score: float) -> str:
    """Classify risk score into level."""
    if score >= 0.7:
        return "HIGH"
    elif score >= 0.4:
        return "MEDIUM"
    else:
        return "LOW"


# ──────────────── Traffic Amplification ────────────────
# Traffic weight: 25% of final score comes from traffic
TRAFFIC_WEIGHT = 0.15
# Base risk weight: 85%
BASE_WEIGHT = 0.85
# Amplification power: higher = more aggressive scaling
TRAFFIC_POWER = 1.15


def _apply_traffic(base_score: float, traffic_factor: float) -> float:
    """
    Apply amplified traffic factor to base risk score.

    Uses weighted blending: final = BASE_WEIGHT * base + TRAFFIC_WEIGHT * traffic_adjusted
    where traffic_adjusted = base * (traffic_factor ^ TRAFFIC_POWER)
    """
    if traffic_factor <= 0:
        return base_score

    # Amplify: e.g. 1.3x traffic → 1.3^1.8 ≈ 1.62x multiplier
    amplified = traffic_factor ** TRAFFIC_POWER
    traffic_adjusted = base_score * amplified

    # Weighted blend
    final = BASE_WEIGHT * base_score + TRAFFIC_WEIGHT * traffic_adjusted
    return min(1.0, final)


def _primary_factor(row: dict, dynamic: dict, traffic_factor: float = 1.0) -> str:
    """Generate human-readable primary risk factor string."""
    factors = []
    if traffic_factor > 1.05:
        severity = "Moderate" if traffic_factor < 1.3 else "Heavy"
        factors.append(f"{severity} Traffic ({traffic_factor:.1f}x congestion)")
    if dynamic.get("Road_Surface_Conditions", 1) >= 2:
        factors.append("Wet roads")
    if dynamic.get("is_dark", 0):
        factors.append("Low visibility (dark)")
    if row.get("Junction_Detail", 0) > 0:
        factors.append("Junction ahead")
    if row.get("Speed_limit", 30) >= 60:
        factors.append(f"High speed zone ({row['Speed_limit']} km/h)")
    if dynamic.get("is_rush_hour", 0):
        factors.append("Rush hour traffic")
    if dynamic.get("visibility_km", 10) < 5:
        factors.append("Poor visibility")

    return " + ".join(factors[:3]) if factors else "Normal conditions"


def _should_recompute(dynamic: dict) -> bool:
    """Check if cache is stale."""
    if _cache["geojson"] is None or _cache["computed_at"] is None:
        return True
    elapsed = (datetime.now() - _cache["computed_at"]).total_seconds()
    if elapsed > CACHE_TTL:
        return True
    if _cache["weather_condition"] != dynamic.get("weather_main"):
        return True
    return False


def compute_grid_risk(model_path: str = DEFAULT_MODEL,
                       grid_path: str = DEFAULT_GRID,
                       center_lat: float = 19.076,
                       center_lng: float = 72.877,
                       use_traffic: bool = False) -> dict:
    """
    Compute risk scores for all grid cells.
    If use_traffic=True, applies a traffic multiplier to the user's specific location risk.

    Returns dict with:
        - user_risk: risk info for the user's nearest cell
        - grid: GeoJSON FeatureCollection
        - conditions: current conditions info
    """
    # Fetch dynamic features for the user's location
    dynamic = get_dynamic_features(center_lat, center_lng)
    
    # Traffic factor (only computed if requested, to save API calls)
    traffic_factor = 1.0
    if use_traffic:
        traffic_factor = get_traffic_factor(center_lat, center_lng)

    # Check cache
    if not _should_recompute(dynamic):
        elapsed = (datetime.now() - _cache["computed_at"]).total_seconds()
        # Just update user cell from cached data
        geojson = _cache["geojson"]
        grid_df = pd.read_parquet(grid_path)
        cells = list(zip(grid_df["latitude"], grid_df["longitude"]))
        user_cell = find_nearest_cell(center_lat, center_lng, cells)

        # Find user's cell in cached GeoJSON
        user_feature = None
        for f in geojson["features"]:
            coords = f["geometry"]["coordinates"]
            if (abs(coords[1] - user_cell[0]) < 0.001 and
                    abs(coords[0] - user_cell[1]) < 0.001):
                user_feature = f
                break

        user_score = user_feature["properties"]["risk_score"] if user_feature else 0.5
        final_score = _apply_traffic(user_score, traffic_factor)
        return {
            "user_risk": {
                "level": _risk_level(final_score),
                "score": round(final_score, 4),
                "primary_factor": _primary_factor(
                    user_feature["properties"] if user_feature else {},
                    dynamic,
                    traffic_factor
                ),
                "conditions_factored": True,
            },
            "grid": geojson,
            "conditions": {
                "weather": dynamic["weather_main"],
                "temperature_c": dynamic["temperature_c"],
                "visibility_km": dynamic["visibility_km"],
                "time": dynamic["time_str"],
                "is_rush_hour": bool(dynamic["is_rush_hour"]),
                "traffic_factor": round(traffic_factor, 2),
                "grid_age_minutes": round(elapsed / 60, 1),
            },
        }

    # ── Recompute ──
    print("  Computing grid risk scores ...")

    # Load model
    bundle = joblib.load(model_path)
    model = bundle["model"]
    feature_names = bundle["features"]

    # Load static grid
    grid_df = pd.read_parquet(grid_path)

    # Rename static grid columns to match model features
    grid_df = grid_df.rename(columns=COLUMN_MAP)

    # Broadcast dynamic features across all cells
    # Use interpolated weather: sample 5 points, interpolate per cell
    print("  Fetching weather samples for interpolation ...")
    weather_samples = get_interpolated_weather_samples()
    print(f"  ✓ Got {len(weather_samples)} weather samples")

    # For each grid cell, compute interpolated dynamic features
    dynamic_cols = ["Weather_Conditions", "Road_Surface_Conditions",
                    "Light_Conditions", "hour", "day_of_week", "month",
                    "is_rush_hour", "is_weekend", "is_dark"]

    # Initialize columns
    for col in dynamic_cols:
        grid_df[col] = 0

    # Interpolate weather per cell
    for i in range(len(grid_df)):
        cell_lat = grid_df.iloc[i]["latitude"]
        cell_lng = grid_df.iloc[i]["longitude"]
        cell_dynamic = get_interpolated_features(cell_lat, cell_lng, weather_samples)
        for col in dynamic_cols:
            grid_df.iat[i, grid_df.columns.get_loc(col)] = cell_dynamic[col]

    # Use center-point dynamic for display (user-facing conditions)
    dynamic = get_dynamic_features(center_lat, center_lng)

    # Ensure all model features are present
    for feat in feature_names:
        if feat not in grid_df.columns:
            grid_df[feat] = 0

    # Build feature matrix in correct order
    X = grid_df[feature_names].values

    # Predict probabilities: [P(fatal), P(serious), P(slight)]
    proba = model.predict_proba(X)

    # Risk score = weighted severity
    # P(fatal)*1.0 + P(serious)*0.6 + P(slight)*0.2
    risk_scores = proba[:, 0] * 1.0 + proba[:, 1] * 0.6 + proba[:, 2] * 0.2

    # Build GeoJSON
    cells_data = []
    for i in range(len(grid_df)):
        score = round(float(risk_scores[i]), 4)
        cells_data.append({
            "lat": float(grid_df.iloc[i]["latitude"]),
            "lng": float(grid_df.iloc[i]["longitude"]),
            "risk_score": score,
            "risk_level": _risk_level(score),
            "speed_limit": int(grid_df.iloc[i].get("Speed_limit", 30)),
            "junction": int(grid_df.iloc[i].get("Junction_Detail", 0)) > 0,
        })

    geojson = to_geojson(cells_data)

    # Update cache
    _cache["geojson"] = geojson
    _cache["computed_at"] = datetime.now()
    _cache["weather_condition"] = dynamic["weather_main"]
    _cache["dynamic_features"] = dynamic

    # Find user's cell
    cells = list(zip(grid_df["latitude"], grid_df["longitude"]))
    user_cell = find_nearest_cell(center_lat, center_lng, cells)
    user_idx = cells.index(user_cell)
    user_score = float(risk_scores[user_idx])
    user_row = grid_df.iloc[user_idx].to_dict()

    # Apply amplified traffic factor to user score
    final_user_score = _apply_traffic(user_score, traffic_factor)

    return {
        "user_risk": {
            "level": _risk_level(final_user_score),
            "score": round(final_user_score, 4),
            "primary_factor": _primary_factor(user_row, dynamic, traffic_factor),
            "conditions_factored": True,
        },
        "grid": geojson,
        "conditions": {
            "weather": dynamic["weather_main"],
            "temperature_c": dynamic["temperature_c"],
            "visibility_km": dynamic["visibility_km"],
            "time": dynamic["time_str"],
            "is_rush_hour": bool(dynamic["is_rush_hour"]),
            "traffic_factor": round(traffic_factor, 2),
            "grid_age_minutes": 0,
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Test risk engine")
    parser.add_argument("--lat", type=float, default=19.076)
    parser.add_argument("--lng", type=float, default=72.877)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--grid",  default=DEFAULT_GRID)
    args = parser.parse_args()

    from dotenv import load_dotenv
    load_dotenv()

    result = compute_grid_risk(args.model, args.grid, args.lat, args.lng)

    import json
    print("\n" + "=" * 60)
    print("Risk Engine Output")
    print("=" * 60)
    print(f"\nUser Risk: {result['user_risk']}")
    print(f"Conditions: {result['conditions']}")
    print(f"Grid cells: {len(result['grid']['features'])}")
    print(f"\nSample GeoJSON feature:")
    print(json.dumps(result["grid"]["features"][0], indent=2))


if __name__ == "__main__":
    main()
