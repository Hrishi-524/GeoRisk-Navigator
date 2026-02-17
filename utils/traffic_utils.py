"""
traffic_utils.py — Google Maps Traffic API Integration.

Fetches real-time traffic data (duration in traffic vs normal duration)
from Google Distance Matrix API for a short generated route around a point,
and returns a traffic multiplier for risk calculation.
"""

import os
import requests
from dotenv import load_dotenv

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_MAPS_API_KEY", "")
BASE_URL = "https://maps.googleapis.com/maps/api/distancematrix/json"


def get_traffic_factor(lat: float, lng: float) -> float:
    """
    Calculate traffic risk factor for a location using Google Distance Matrix.

    Generates a short route (approx 1km east) and compares:
    traffic_factor = duration_in_traffic / duration

    Returns:
        float: Traffic multiplier (e.g. 1.5 = heavy traffic, 1.0 = normal, 0.8 = clear)
        Returns 1.0 if API call fails or key is missing.
    """
    if not GOOGLE_API_KEY:
        print("  ⚠️  No GOOGLE_MAPS_API_KEY set, using default traffic factor 1.0")
        return 1.0

    try:
        # Create a destination point slightly offset (~1km east)
        # 0.01 deg lat ~ 1.1km
        dest_lat = lat
        dest_lng = lng + 0.01

        params = {
            "origins": f"{lat},{lng}",
            "destinations": f"{dest_lat},{dest_lng}",
            "departure_time": "now",
            "traffic_model": "best_guess",
            "key": GOOGLE_API_KEY,
        }

        resp = requests.get(BASE_URL, params=params, timeout=5)
        resp.raise_for_status()
        data = resp.json()

        if data["status"] != "OK":
            print(f"  ⚠️  Google Maps API Error: {data['status']}")
            return 1.0

        element = data["rows"][0]["elements"][0]
        if element["status"] != "OK":
            return 1.0

        duration = element["duration"]["value"]
        duration_traffic = element.get("duration_in_traffic", {}).get("value", duration)

        if duration == 0:
            return 1.0

        # Factor: duration_in_traffic / duration
        # Example: 15 mins in traffic / 10 mins normal = 1.5x factor
        factor = duration_traffic / duration

        # Cap factor to reasonable bounds (0.5x to 3.0x)
        return max(0.5, min(factor, 3.0))

    except Exception as e:
        print(f"  ⚠️  Traffic API request failed: {e}")
        return 1.0
