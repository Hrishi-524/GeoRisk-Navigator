"""
dynamic_features.py — Fetch runtime weather + time features.

Supports both single-point weather and multi-point interpolated weather
for the grid cells using IDW interpolation.
"""

import os
import sys
from datetime import datetime
from typing import Dict, List, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from utils.weather_utils import (
    get_current_weather,
    get_light_conditions,
    sample_weather_at_points,
    interpolate_weather,
    get_mumbai_sample_points,
)


def _time_features() -> Dict:
    """Generate time-based features."""
    now = datetime.now()
    hour = now.hour
    day_of_week = now.isoweekday()  # 1=Monday...7=Sunday
    # STATS19 uses 1=Sunday...7=Saturday, so remap
    stats19_dow = (day_of_week % 7) + 1  # Mon=2,...,Sat=7,Sun=1
    month = now.month

    return {
        "hour": hour,
        "day_of_week": stats19_dow,
        "month": month,
        "is_rush_hour": 1 if (7 <= hour <= 9) or (16 <= hour <= 19) else 0,
        "is_weekend": 1 if stats19_dow in [1, 7] else 0,  # Sun=1, Sat=7
        "is_dark": 1 if hour < 6 or hour >= 19 else 0,
        "time_str": now.strftime("%H:%M"),
        "Light_Conditions": get_light_conditions(hour),
    }


def get_dynamic_features(lat: float, lng: float) -> Dict:
    """
    Fetch current dynamic features for a single location.

    Returns dict with STATS19-encoded features plus raw weather info.
    """
    time_feat = _time_features()
    weather = get_current_weather(lat, lng)

    return {
        # STATS19 encoded features (for model)
        "Weather_Conditions": weather["weather_conditions"],
        "Road_Surface_Conditions": weather["road_surface_conditions"],
        "Light_Conditions": time_feat["Light_Conditions"],
        "hour": time_feat["hour"],
        "day_of_week": time_feat["day_of_week"],
        "month": time_feat["month"],
        "is_rush_hour": time_feat["is_rush_hour"],
        "is_weekend": time_feat["is_weekend"],
        "is_dark": time_feat["is_dark"],

        # Raw values (for frontend display)
        "weather_main": weather["weather_main"],
        "temperature_c": weather["temperature_c"],
        "visibility_km": weather["visibility_km"],
        "wind_speed": weather["wind_speed"],
        "humidity": weather["humidity"],
        "time_str": time_feat["time_str"],
    }


def get_interpolated_weather_samples() -> List[Dict]:
    """
    Fetch weather from 5 sample points across Mumbai.
    Call this once per refresh cycle, then pass results to
    get_interpolated_features() for each grid cell.
    """
    points = get_mumbai_sample_points()
    return sample_weather_at_points(points)


def get_interpolated_features(
    lat: float,
    lng: float,
    weather_samples: List[Dict],
) -> Dict:
    """
    Get dynamic features for a grid cell using interpolated weather.

    Uses pre-fetched weather samples and IDW interpolation to
    estimate weather at the given lat/lng without extra API calls.
    """
    time_feat = _time_features()

    # Interpolate weather from samples
    weather = interpolate_weather(lat, lng, weather_samples)

    return {
        # STATS19 encoded features (for model)
        "Weather_Conditions": weather["weather_conditions"],
        "Road_Surface_Conditions": weather["road_surface_conditions"],
        "Light_Conditions": time_feat["Light_Conditions"],
        "hour": time_feat["hour"],
        "day_of_week": time_feat["day_of_week"],
        "month": time_feat["month"],
        "is_rush_hour": time_feat["is_rush_hour"],
        "is_weekend": time_feat["is_weekend"],
        "is_dark": time_feat["is_dark"],

        # Raw values (for frontend display — use interpolated values)
        "weather_main": weather["weather_main"],
        "temperature_c": weather["temperature_c"],
        "visibility_km": weather["visibility_km"],
        "wind_speed": weather["wind_speed"],
        "humidity": weather["humidity"],
        "time_str": time_feat["time_str"],
    }
