"""
weather_utils.py — Google Weather API + Spatial Interpolation.

Fetches current weather from Google Weather API and provides
inverse-distance-weighted (IDW) interpolation for grid cells.
"""

import os
import math
from typing import Dict, List, Tuple
from datetime import datetime
import requests
from dotenv import load_dotenv

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_MAPS_API_KEY", "")
GOOGLE_WEATHER_URL = "https://weather.googleapis.com/v1/currentConditions:lookup"

# ──────────────── Weather → STATS19 Mappings ────────────────
# Google Weather API uses descriptive condition strings
WEATHER_MAP = {
    "Clear": 1,         # Fine no high winds
    "Clouds": 1,
    "Partly Cloudy": 1,
    "Mostly Cloudy": 1,
    "Overcast": 1,
    "Rain": 2,          # Raining
    "Light Rain": 2,
    "Heavy Rain": 2,
    "Drizzle": 2,
    "Snow": 3,          # Snowing
    "Light Snow": 3,
    "Heavy Snow": 3,
    "Mist": 4,          # Fog or mist
    "Fog": 4,
    "Haze": 4,
    "Smoke": 4,
    "Dust": 5,          # Windy/dusty
    "Sand": 5,
    "Thunderstorm": 6,  # Fine + high winds
    "Squall": 6,
    "Tornado": 6,
}

SURFACE_MAP = {
    "Clear": 1,         # Dry
    "Clouds": 1,
    "Partly Cloudy": 1,
    "Mostly Cloudy": 1,
    "Overcast": 1,
    "Rain": 2,          # Wet/damp
    "Light Rain": 2,
    "Heavy Rain": 2,
    "Drizzle": 2,
    "Snow": 3,          # Snow
    "Light Snow": 3,
    "Heavy Snow": 3,
    "Fog": 2,           # Wet (fog = damp)
    "Mist": 2,
    "Haze": 1,
    "Smoke": 1,
    "Dust": 1,
    "Sand": 1,
    "Thunderstorm": 2,
    "Squall": 2,
    "Tornado": 2,
}

# Default fallback when API is unavailable
DEFAULT_WEATHER = {
    "weather_main": "Clear",
    "weather_conditions": 1,       # Fine
    "road_surface_conditions": 1,  # Dry
    "temperature_c": 28,
    "visibility_km": 10,
    "wind_speed": 5,
    "humidity": 50,
}


def _parse_google_weather(data: dict) -> Dict:
    """Parse Google Weather API response into our standard format."""
    # Google Weather API returns currentConditions with nested objects
    condition = data.get("condition", {})
    temperature = data.get("temperature", {})
    humidity_data = data.get("humidity", {})
    wind = data.get("wind", {})
    visibility = data.get("visibility", {})

    # Extract description — map to closest STATS19 category
    description = condition.get("description", "Clear")
    weather_main = _normalize_condition(description)

    temp_c = temperature.get("degrees", 28)
    vis_km = visibility.get("distance", 10000)
    wind_speed = wind.get("speed", {}).get("value", 0)
    humid = humidity_data.get("percentage", 50)

    return {
        "weather_main": weather_main,
        "weather_conditions": WEATHER_MAP.get(weather_main, 1),
        "road_surface_conditions": SURFACE_MAP.get(weather_main, 1),
        "temperature_c": round(temp_c, 1),
        "visibility_km": round(vis_km, 1),
        "wind_speed": round(wind_speed, 1),
        "humidity": humid,
    }


def _normalize_condition(description: str) -> str:
    """Normalize Google Weather description to our mapping keys."""
    desc_lower = description.lower()
    if "thunder" in desc_lower:
        return "Thunderstorm"
    if "snow" in desc_lower:
        return "Snow"
    if "rain" in desc_lower or "shower" in desc_lower:
        return "Rain"
    if "drizzle" in desc_lower:
        return "Drizzle"
    if "fog" in desc_lower:
        return "Fog"
    if "mist" in desc_lower:
        return "Mist"
    if "haze" in desc_lower:
        return "Haze"
    if "smoke" in desc_lower:
        return "Smoke"
    if "dust" in desc_lower:
        return "Dust"
    if "sand" in desc_lower:
        return "Sand"
    if "cloud" in desc_lower or "overcast" in desc_lower:
        return "Clouds"
    if "clear" in desc_lower or "sunny" in desc_lower:
        return "Clear"
    return "Clear"


def get_current_weather(lat: float, lng: float) -> Dict:
    """
    Fetch current weather conditions from Google Weather API.

    Returns dict with STATS19-encoded weather/surface conditions,
    plus raw weather data (temperature, visibility, etc.).
    """
    if not GOOGLE_API_KEY:
        print("  ⚠️  No GOOGLE_MAPS_API_KEY set, using defaults")
        return DEFAULT_WEATHER.copy()

    try:
        params = {
            "key": GOOGLE_API_KEY,
            "location.latitude": lat,
            "location.longitude": lng,
        }
        resp = requests.get(GOOGLE_WEATHER_URL, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        return _parse_google_weather(data)

    except Exception as e:
        print(f"  ⚠️  Google Weather API error: {e}, using defaults")
        return DEFAULT_WEATHER.copy()


# ──────────────── Spatial Interpolation ────────────────

def _haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Haversine distance in km between two points."""
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlng = math.radians(lng2 - lng1)
    a = math.sin(dlat / 2) ** 2 + \
        math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * \
        math.sin(dlng / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c


def sample_weather_at_points(sample_points: List[Tuple[float, float]]) -> List[Dict]:
    """
    Fetch weather for a set of sample points across the grid.
    Returns list of weather dicts with lat/lng attached.
    """
    results = []
    for lat, lng in sample_points:
        w = get_current_weather(lat, lng)
        w["sample_lat"] = lat
        w["sample_lng"] = lng
        results.append(w)
    return results


def interpolate_weather(
    target_lat: float,
    target_lng: float,
    samples: List[Dict],
    power: float = 2.0,
) -> Dict:
    """
    Inverse Distance Weighted (IDW) interpolation of weather data.

    For numeric fields (temperature, visibility, wind, humidity),
    we interpolate between sample points.
    For categorical fields (weather_main, conditions codes),
    we use the nearest sample point.

    Args:
        target_lat: Target latitude
        target_lng: Target longitude
        samples: List of weather dicts from sample_weather_at_points()
        power: IDW power parameter (higher = more local influence)

    Returns:
        Interpolated weather dict
    """
    if not samples:
        return DEFAULT_WEATHER.copy()

    if len(samples) == 1:
        result = samples[0].copy()
        result.pop("sample_lat", None)
        result.pop("sample_lng", None)
        return result

    # Calculate distances from target to each sample
    distances = []
    for s in samples:
        d = _haversine_km(target_lat, target_lng, s["sample_lat"], s["sample_lng"])
        distances.append(max(d, 0.001))  # Avoid division by zero

    # Check if target is very close to a sample point
    min_dist_idx = distances.index(min(distances))
    if distances[min_dist_idx] < 0.05:  # Within 50m
        result = samples[min_dist_idx].copy()
        result.pop("sample_lat", None)
        result.pop("sample_lng", None)
        return result

    # IDW weights
    weights = [1.0 / (d ** power) for d in distances]
    total_weight = sum(weights)
    norm_weights = [w / total_weight for w in weights]

    # Interpolate numeric fields
    interp_temp = sum(w * s["temperature_c"] for w, s in zip(norm_weights, samples))
    interp_vis = sum(w * s["visibility_km"] for w, s in zip(norm_weights, samples))
    interp_wind = sum(w * s["wind_speed"] for w, s in zip(norm_weights, samples))
    interp_humid = sum(w * s["humidity"] for w, s in zip(norm_weights, samples))

    # Categorical: use nearest sample
    nearest = samples[min_dist_idx]

    return {
        "weather_main": nearest["weather_main"],
        "weather_conditions": nearest["weather_conditions"],
        "road_surface_conditions": nearest["road_surface_conditions"],
        "temperature_c": round(interp_temp, 1),
        "visibility_km": round(interp_vis, 1),
        "wind_speed": round(interp_wind, 1),
        "humidity": round(interp_humid),
    }


def get_mumbai_sample_points() -> List[Tuple[float, float]]:
    """
    Return 5 sample points across Mumbai's bounding box
    (4 corners + center) for weather interpolation.
    """
    return [
        (19.076, 72.877),   # Center (CST / Fort area)
        (18.92, 72.80),     # South-West (Colaba)
        (18.92, 72.95),     # South-East (Navi Mumbai)
        (19.23, 72.80),     # North-West (Andheri)
        (19.23, 72.95),     # North-East (Thane)
    ]


def get_light_conditions(hour: int) -> int:
    """
    Map hour of day to STATS19 light conditions.
    1=daylight, 4=dark+lit, 5=dark+unlit, 6=dark+unknown
    For simplicity, assume urban areas (dark+lit).
    """
    if 6 <= hour <= 18:
        return 1  # daylight
    else:
        return 4  # dark, street lit (urban assumption)
