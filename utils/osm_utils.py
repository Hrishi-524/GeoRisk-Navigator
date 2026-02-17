"""
osm_utils.py — OpenStreetMap road feature extraction via Overpass API.

Queries Overpass for road/junction info around a lat/lng point,
maps OSM tags to STATS19 encoded values.
"""

import time
from typing import Dict, Optional
import requests

OVERPASS_URL = "https://overpass-api.de/api/interpreter"

# ──────────────── OSM → STATS19 Mappings ────────────────
OSM_ROAD_TYPE_MAP = {
    "motorway": 2,       # dual carriageway
    "motorway_link": 7,  # slip road
    "trunk": 2,
    "trunk_link": 7,
    "primary": 3,        # dual carriageway
    "primary_link": 7,
    "secondary": 6,      # single carriageway
    "secondary_link": 7,
    "tertiary": 6,
    "tertiary_link": 7,
    "residential": 6,
    "unclassified": 6,
    "living_street": 6,
    "service": 6,
}

OSM_SPEED_MAP = {
    "motorway": 70,
    "motorway_link": 50,
    "trunk": 60,
    "trunk_link": 40,
    "primary": 40,
    "primary_link": 30,
    "secondary": 30,
    "tertiary": 30,
    "residential": 20,
    "unclassified": 30,
    "living_street": 20,
    "service": 20,
}

# Default STATS19 features when no road found
DEFAULT_FEATURES = {
    "road_type": 6,          # single carriageway
    "speed_limit": 30,
    "junction_detail": 0,    # no junction
    "junction_control": 0,   # no control
    "urban_or_rural": 1,     # urban
    "pedestrian_crossing": 0,  # none
}


def _query_overpass(lat: float, lng: float, radius: int = 200) -> Optional[Dict]:
    """Query Overpass API for road data near a point."""
    query = f"""
    [out:json][timeout:10];
    (
      way["highway"](around:{radius},{lat},{lng});
      node["highway"="traffic_signals"](around:{radius},{lat},{lng});
      node["highway"="crossing"](around:{radius},{lat},{lng});
    );
    out body;
    """
    try:
        resp = requests.post(OVERPASS_URL, data={"data": query}, timeout=15)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        print(f"  ⚠️  Overpass query failed for ({lat}, {lng}): {e}")
        return None


def fetch_road_features(lat: float, lng: float, radius: int = 200) -> Dict:
    """
    Fetch STATS19-encoded road features for a location via OSM.

    Returns dict with: road_type, speed_limit, junction_detail,
                       junction_control, urban_or_rural, pedestrian_crossing
    """
    data = _query_overpass(lat, lng, radius)
    if not data or "elements" not in data:
        return DEFAULT_FEATURES.copy()

    elements = data["elements"]
    ways = [e for e in elements if e.get("type") == "way"]
    nodes = [e for e in elements if e.get("type") == "node"]

    if not ways:
        return DEFAULT_FEATURES.copy()

    # Pick the most significant road (highest in hierarchy)
    road_priority = list(OSM_ROAD_TYPE_MAP.keys())
    best_way = None
    best_priority = len(road_priority)

    for way in ways:
        hw = way.get("tags", {}).get("highway", "")
        if hw in road_priority:
            pri = road_priority.index(hw)
            if pri < best_priority:
                best_priority = pri
                best_way = way

    if best_way is None:
        best_way = ways[0]

    tags = best_way.get("tags", {})
    highway_type = tags.get("highway", "residential")

    # Check for roundabout
    junction_tag = tags.get("junction", "")
    is_roundabout = junction_tag == "roundabout"

    # Road type
    if is_roundabout:
        road_type = 1  # roundabout
    else:
        road_type = OSM_ROAD_TYPE_MAP.get(highway_type, 6)

    # Speed limit
    maxspeed_tag = tags.get("maxspeed", "")
    if maxspeed_tag and maxspeed_tag.isdigit():
        speed_limit = int(maxspeed_tag)
    else:
        speed_limit = OSM_SPEED_MAP.get(highway_type, 30)

    # Junction detection — count nearby intersecting ways
    num_ways = len(ways)
    if is_roundabout:
        junction_detail = 1  # roundabout
    elif num_ways >= 4:
        junction_detail = 5  # crossroads
    elif num_ways >= 3:
        junction_detail = 3  # T-junction
    else:
        junction_detail = 0  # no junction

    # Junction control — check for traffic signals nearby
    has_signals = any(
        n.get("tags", {}).get("highway") == "traffic_signals" for n in nodes
    )
    if junction_detail == 0:
        junction_control = 0  # no junction
    elif has_signals:
        junction_control = 1  # signals
    else:
        junction_control = 4  # uncontrolled

    # Urban/rural — residential or low speed = urban
    is_urban = highway_type in ["residential", "living_street", "tertiary", "secondary"]
    urban_or_rural = 1 if is_urban or speed_limit <= 40 else 2

    # Pedestrian crossing
    has_crossing = any(
        n.get("tags", {}).get("highway") == "crossing" for n in nodes
    )
    pedestrian_crossing = 1 if has_crossing else 0  # 1=zebra (generic crossing)

    return {
        "road_type": road_type,
        "speed_limit": speed_limit,
        "junction_detail": junction_detail,
        "junction_control": junction_control,
        "urban_or_rural": urban_or_rural,
        "pedestrian_crossing": pedestrian_crossing,
    }


def fetch_road_features_batch(cells, radius: int = 200,
                               delay: float = 0.2) -> list:
    """
    Fetch road features for a batch of cells with rate limiting.

    Args:
        cells: list of (lat, lng) tuples
        radius: search radius in meters
        delay: seconds between Overpass API calls

    Returns:
        list of feature dicts
    """
    results = []
    total = len(cells)
    for i, (lat, lng) in enumerate(cells):
        if i > 0 and i % 50 == 0:
            print(f"    Progress: {i}/{total} cells ...")
        features = fetch_road_features(lat, lng, radius)
        results.append(features)
        time.sleep(delay)  # Rate limit
    return results
