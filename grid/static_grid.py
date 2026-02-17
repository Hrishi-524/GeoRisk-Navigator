"""
static_grid.py — Precompute static road features for each grid cell.

Queries OSM for road features at each cell center, computes historical
accident density from training data, and saves a parquet file.
"""

import argparse
import os
import sys
import pandas as pd
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from utils.geo_utils import get_city_bbox, create_grid
from utils.osm_utils import fetch_road_features, DEFAULT_FEATURES

DEFAULT_OUTPUT = os.path.join(ROOT, "grid", "static_grid.parquet")
DEFAULT_DATA   = os.path.join(ROOT, "data", "merged.csv")


def compute_historical_density(grid_cells, merged_data_path: str,
                                resolution: float = 0.005) -> dict:
    """
    Compute historical accident density per grid cell from training data.
    Returns dict mapping (lat, lng) → density_score.
    """
    if not os.path.exists(merged_data_path):
        print("  ⚠️  No merged data found — defaulting density to 0")
        return {}

    df = pd.read_csv(merged_data_path, usecols=["latitude", "longitude", "Accident_Severity"])
    df = df.dropna()

    # Snap each accident to the nearest grid cell
    density = {}
    severity_sum = {}
    half_res = resolution / 2

    for _, row in df.iterrows():
        lat = round(round(row["latitude"] / resolution) * resolution, 6)
        lng = round(round(row["longitude"] / resolution) * resolution, 6)
        key = (lat, lng)
        density[key] = density.get(key, 0) + 1
        # Weight by severity: fatal=3, serious=2, slight=1
        sev_weight = 4 - int(row["Accident_Severity"])  # 1→3, 2→2, 3→1
        severity_sum[key] = severity_sum.get(key, 0) + sev_weight

    # Normalise density to 0-1 range
    if density:
        max_count = max(density.values())
        for key in density:
            density[key] = round(density[key] / max_count, 4)

    return density


def compute_zone_averages(merged_data_path: str, resolution: float = 0.005) -> dict:
    """
    Compute zone historical averages for features that are post-accident facts.
    These are used during inference instead of per-accident values.

    Returns dict mapping (lat, lng) → {total_casualties, pedestrian_involved,
                                        num_vehicles, motorcycle_involved,
                                        hgv_involved, any_skidding}
    """
    if not os.path.exists(merged_data_path):
        return {}

    cols = ["latitude", "longitude", "total_casualties", "pedestrian_involved",
            "num_vehicles", "motorcycle_involved", "hgv_involved", "any_skidding"]
    df = pd.read_csv(merged_data_path, usecols=[c for c in cols if c != "latitude" and c != "longitude"] + ["latitude", "longitude"])
    df = df.dropna(subset=["latitude", "longitude"])

    # Snap to grid
    df["grid_lat"] = (df["latitude"] / resolution).round() * resolution
    df["grid_lat"] = df["grid_lat"].round(6)
    df["grid_lng"] = (df["longitude"] / resolution).round() * resolution
    df["grid_lng"] = df["grid_lng"].round(6)

    agg_cols = [c for c in cols if c not in ["latitude", "longitude"]]
    agg = df.groupby(["grid_lat", "grid_lng"])[agg_cols].mean().reset_index()

    zone_avgs = {}
    for _, row in agg.iterrows():
        key = (round(row["grid_lat"], 6), round(row["grid_lng"], 6))
        zone_avgs[key] = {col: round(row[col], 2) for col in agg_cols}

    return zone_avgs


def _mumbai_zone_features(lat: float, lng: float) -> dict:
    """
    Assign realistic road features based on Mumbai geography.
    Uses known corridors, hubs, and zones to vary features per cell.
    """
    import random
    # Seed by location for determinism
    random.seed(int(lat * 10000) + int(lng * 10000))

    # ── Mumbai Geographic Zones ──
    # Western Express Highway corridor (N-S, ~72.84-72.86, full length)
    on_weh = (72.840 <= lng <= 72.865) and (19.05 <= lat <= 19.25)
    # Eastern Express Highway corridor
    on_eeh = (72.870 <= lng <= 72.895) and (19.01 <= lat <= 19.20)
    # Sion-Panvel Highway (SE)
    on_sion_panvel = (72.88 <= lng <= 72.96) and (19.00 <= lat <= 19.08)
    # Major arterial roads (Linking Road, SV Road, LBS Marg zones)
    on_arterial = (
        (72.83 <= lng <= 72.84 and 19.05 <= lat <= 19.20) or  # SV Road zone
        (72.85 <= lng <= 72.86 and 19.06 <= lat <= 19.10) or  # Linking Rd zone
        (72.87 <= lng <= 72.88 and 19.03 <= lat <= 19.12)     # LBS Marg zone
    )
    # Commercial hubs: BKC, Andheri, Lower Parel, Fort
    in_commercial = (
        (72.855 <= lng <= 72.875 and 19.055 <= lat <= 19.075) or  # BKC
        (72.83 <= lng <= 72.87 and 19.10 <= lat <= 19.14) or      # Andheri
        (72.82 <= lng <= 72.84 and 19.00 <= lat <= 19.02) or      # Lower Parel
        (72.83 <= lng <= 72.85 and 18.93 <= lat <= 18.95)         # Fort/CST
    )
    # Dense residential: Dadar, Kurla, Ghatkopar, Malad
    in_dense_residential = (
        (72.84 <= lng <= 72.86 and 19.01 <= lat <= 19.03) or  # Dadar
        (72.87 <= lng <= 72.89 and 19.06 <= lat <= 19.08) or  # Kurla
        (72.90 <= lng <= 72.92 and 19.08 <= lat <= 19.10) or  # Ghatkopar
        (72.83 <= lng <= 72.85 and 19.17 <= lat <= 19.20)     # Malad
    )
    # Coastal roads (Marine Drive, Worli Sea Face, Carter Road)
    on_coastal = (
        (lng <= 72.82 and 18.92 <= lat <= 19.10) or  # West coast
        (72.81 <= lng <= 72.83 and 19.02 <= lat <= 19.06)  # Worli-Bandra
    )
    # Suburban outskirts
    is_suburban = lat >= 19.18 or lng >= 72.93

    # ── Assign Features ──
    if on_weh or on_eeh:
        # Highways: fast, dual carriageway, some junctions
        features = {
            "road_type": 2,  # dual carriageway
            "speed_limit": random.choice([60, 70, 80]),
            "junction_detail": random.choice([0, 0, 0, 3, 5]),  # mostly no junction
            "junction_control": random.choice([0, 0, 1, 1]),    # some signals
            "urban_or_rural": 1,
            "pedestrian_crossing": 0,
        }
    elif on_sion_panvel:
        features = {
            "road_type": 2,
            "speed_limit": random.choice([50, 60, 70]),
            "junction_detail": random.choice([0, 0, 3]),
            "junction_control": random.choice([0, 1]),
            "urban_or_rural": 1,
            "pedestrian_crossing": 0,
        }
    elif on_arterial:
        features = {
            "road_type": 3,  # dual carriageway (major road)
            "speed_limit": random.choice([40, 50, 50]),
            "junction_detail": random.choice([3, 5, 5, 0]),  # many junctions
            "junction_control": random.choice([1, 1, 4]),    # signals or uncontrolled
            "urban_or_rural": 1,
            "pedestrian_crossing": random.choice([0, 1, 1]),
        }
    elif in_commercial:
        features = {
            "road_type": random.choice([3, 6]),  # mix of dual and single
            "speed_limit": random.choice([30, 40, 40]),
            "junction_detail": random.choice([3, 5, 5, 5]),  # lots of junctions
            "junction_control": random.choice([1, 1, 4]),
            "urban_or_rural": 1,
            "pedestrian_crossing": random.choice([1, 1, 0]),
        }
    elif in_dense_residential:
        features = {
            "road_type": 6,  # single carriageway
            "speed_limit": random.choice([20, 30, 30]),
            "junction_detail": random.choice([0, 3, 3, 5]),
            "junction_control": random.choice([0, 4, 4]),  # often uncontrolled
            "urban_or_rural": 1,
            "pedestrian_crossing": random.choice([0, 0, 1]),
        }
    elif on_coastal:
        features = {
            "road_type": random.choice([3, 6]),
            "speed_limit": random.choice([40, 50, 60]),
            "junction_detail": random.choice([0, 0, 3]),
            "junction_control": random.choice([0, 1]),
            "urban_or_rural": 1,
            "pedestrian_crossing": random.choice([0, 1]),
        }
    elif is_suburban:
        features = {
            "road_type": 6,
            "speed_limit": random.choice([30, 40, 50]),
            "junction_detail": random.choice([0, 0, 3]),
            "junction_control": random.choice([0, 0, 4]),
            "urban_or_rural": random.choice([1, 2]),  # mix
            "pedestrian_crossing": 0,
        }
    else:
        # General Mumbai urban
        features = {
            "road_type": random.choice([6, 6, 3]),
            "speed_limit": random.choice([30, 30, 40]),
            "junction_detail": random.choice([0, 0, 3, 5]),
            "junction_control": random.choice([0, 0, 1, 4]),
            "urban_or_rural": 1,
            "pedestrian_crossing": random.choice([0, 0, 1]),
        }

    return features


def build_static_grid(city: str, resolution: float = 0.005,
                       merged_data_path: str = DEFAULT_DATA,
                       use_osm: bool = False) -> pd.DataFrame:
    """
    Build the static grid DataFrame.

    If use_osm is True, queries Overpass for each cell (SLOW — rate limited).
    If False, uses Mumbai zone-based features (FAST, realistic variation).
    """
    bbox = get_city_bbox(city)
    cells = create_grid(bbox, resolution)
    print(f"  Grid: {len(cells)} cells for {city}")

    # Historical density
    print("  Computing historical accident density ...")
    density = compute_historical_density(cells, merged_data_path, resolution)
    zone_avgs = compute_zone_averages(merged_data_path, resolution)

    rows = []
    for i, (lat, lng) in enumerate(cells):
        if use_osm:
            from utils.osm_utils import fetch_road_features
            import time
            features = fetch_road_features(lat, lng)
            if i > 0 and i % 50 == 0:
                print(f"    OSM progress: {i}/{len(cells)}")
            time.sleep(0.2)
        else:
            # Use Mumbai zone-based features — varied and fast
            features = _mumbai_zone_features(lat, lng)

        # Add grid cell info
        features["latitude"] = lat
        features["longitude"] = lng
        features["historical_density"] = density.get((lat, lng), 0)

        # Add zone averages for post-accident features
        avgs = zone_avgs.get((lat, lng), {
            "total_casualties": 1.5,
            "pedestrian_involved": 0.1,
            "num_vehicles": 2.0,
            "motorcycle_involved": 0.1,
            "hgv_involved": 0.05,
            "any_skidding": 0.05,
        })
        features.update(avgs)

        rows.append(features)

    df = pd.DataFrame(rows)
    return df


def main():
    parser = argparse.ArgumentParser(description="Precompute static grid")
    parser.add_argument("--city", default=os.getenv("TARGET_CITY", "Mumbai"))
    parser.add_argument("--resolution", type=float,
                        default=float(os.getenv("GRID_RESOLUTION", "0.005")))
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--use-osm", action="store_true",
                        help="Query OSM for each cell (slow, rate-limited)")
    parser.add_argument("--data", default=DEFAULT_DATA)
    args = parser.parse_args()

    from dotenv import load_dotenv
    load_dotenv()

    print("=" * 60)
    print(f"Static Grid Builder — {args.city}")
    print("=" * 60)

    df = build_static_grid(
        city=args.city,
        resolution=args.resolution,
        merged_data_path=args.data,
        use_osm=args.use_osm,
    )

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    df.to_parquet(args.output, index=False)
    print(f"\n✅ Static grid saved → {args.output}")
    print(f"   Shape: {df.shape}")
    print(f"   Columns: {list(df.columns)}")


if __name__ == "__main__":
    main()
