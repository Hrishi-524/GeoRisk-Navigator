"""
geo_utils.py — Grid creation and GeoJSON utilities.

Creates a rectangular grid of cells covering a bounding box,
converts cell data to GeoJSON for frontend rendering.
"""

import math
from typing import Dict, List, Optional, Tuple


# ──────────────── City Bounding Boxes ────────────────
CITY_BBOXES = {
    "Mumbai": {
        "min_lat": 18.89,
        "max_lat": 19.27,
        "min_lng": 72.77,
        "max_lng": 72.98,
    },
    "London": {
        "min_lat": 51.38,
        "max_lat": 51.62,
        "min_lng": -0.35,
        "max_lng": 0.15,
    },
    "Delhi": {
        "min_lat": 28.40,
        "max_lat": 28.88,
        "min_lng": 76.84,
        "max_lng": 77.35,
    },
}


def get_city_bbox(city: str) -> Dict[str, float]:
    """Return bounding box for a city."""
    if city in CITY_BBOXES:
        return CITY_BBOXES[city]
    raise ValueError(f"Unknown city: {city}. Available: {list(CITY_BBOXES.keys())}")


def create_grid(bbox: Dict[str, float], resolution: float = 0.005
                ) -> List[Tuple[float, float]]:
    """
    Create a grid of cell-center points within a bounding box.

    Args:
        bbox: dict with min_lat, max_lat, min_lng, max_lng
        resolution: grid spacing in degrees (~0.005° ≈ 500m)

    Returns:
        List of (lat, lng) tuples for each cell center.
    """
    cells = []
    lat = bbox["min_lat"]
    while lat <= bbox["max_lat"]:
        lng = bbox["min_lng"]
        while lng <= bbox["max_lng"]:
            cells.append((round(lat, 6), round(lng, 6)))
            lng += resolution
        lat += resolution

    return cells


def find_nearest_cell(lat: float, lng: float,
                      grid: List[Tuple[float, float]]) -> Tuple[float, float]:
    """Find the nearest grid cell to a given coordinate."""
    min_dist = float("inf")
    nearest = grid[0]
    for cell_lat, cell_lng in grid:
        dist = (cell_lat - lat) ** 2 + (cell_lng - lng) ** 2
        if dist < min_dist:
            min_dist = dist
            nearest = (cell_lat, cell_lng)
    return nearest


def to_geojson(cells_with_data: List[Dict]) -> Dict:
    """
    Convert cell data to GeoJSON FeatureCollection.

    Args:
        cells_with_data: list of dicts, each with keys:
            - lat, lng, risk_score, risk_level, speed_limit, junction, etc.
    """
    features = []
    for cell in cells_with_data:
        feature = {
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [cell["lng"], cell["lat"]],
            },
            "properties": {
                "risk_score": round(cell.get("risk_score", 0), 4),
                "risk_level": cell.get("risk_level", "LOW"),
                "speed_limit": cell.get("speed_limit", 30),
                "junction": cell.get("junction", False),
            },
        }
        features.append(feature)

    return {
        "type": "FeatureCollection",
        "features": features,
    }


def haversine(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Distance in km between two lat/lng points."""
    R = 6371  # Earth radius in km
    dlat = math.radians(lat2 - lat1)
    dlng = math.radians(lng2 - lng1)
    a = (math.sin(dlat / 2) ** 2 +
         math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) *
         math.sin(dlng / 2) ** 2)
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
