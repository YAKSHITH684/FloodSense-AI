"""Real-time weather/river discharge integration and village-level GIS layer for FloodSense AI.

Uses:
- GeoNames India (geonames_IN.zip, CC BY 4.0) for real village & town coordinates and elevation
- geoBoundaries IND ADM2 for point-in-polygon district matching
- Natural Earth 10m rivers (EPSG:7755) for metric nearest-river distance
- NASA POWER climatology grid + district fallback for baseline environmental features
- Open-Meteo Weather & GloFAS Flood APIs for real-time precipitation and river discharge
"""

from __future__ import annotations

import logging
import zipfile
from typing import Any

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
import requests
from shapely.geometry import Point

from src.config import (
    CRS_GEO,
    FEATURE_COLUMNS,
    GIS_RAW_DIR,
    MODELS_DIR,
    PROCESSED_DIR,
    RISK_COLORS,
)
from src.data_collection import attach_nasa_power_rainfall
from src.gis_analysis import compute_river_distance, load_administrative_boundaries
from src.predict import classify_risk_level, classify_risk_series

logger = logging.getLogger(__name__)

VILLAGE_FEATURE_CODES = {"PPL", "PPLA", "PPLA2", "PPLA3", "PPLL"}


def build_india_villages_layer(
    max_per_district: int = 6,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Extract curated real Indian villages/towns per district with ML flood susceptibility scores."""
    out_path = PROCESSED_DIR / "india_villages.csv"
    if out_path.exists() and not force_refresh:
        return pd.read_csv(out_path)

    zp = GIS_RAW_DIR / "geonames_IN.zip"
    if not zp.exists():
        resp = requests.get("https://download.geonames.org/export/dump/IN.zip", timeout=90)
        resp.raise_for_status()
        zp.write_bytes(resp.content)

    cols = [
        "geonameid",
        "name",
        "asciiname",
        "alternatenames",
        "latitude",
        "longitude",
        "feature_class",
        "feature_code",
        "country_code",
        "cc2",
        "admin1",
        "admin2",
        "admin3",
        "admin4",
        "population",
        "elevation",
        "dem",
        "timezone",
        "mod_date",
    ]
    with zipfile.ZipFile(zp) as zf:
        with zf.open("IN.txt") as f:
            raw = pd.read_csv(
                f,
                sep="\t",
                header=None,
                names=cols,
                usecols=["geonameid", "name", "latitude", "longitude", "feature_class", "feature_code", "population", "dem"],
                low_memory=False,
            )

    ppl = raw[
        (raw["feature_class"] == "P")
        & (raw["feature_code"].isin(VILLAGE_FEATURE_CODES))
        & (raw["latitude"].between(6.5, 37.5))
        & (raw["longitude"].between(68.0, 97.5))
        & (raw["dem"].notna())
    ].copy()

    # Spatial join to analyzed Indian districts
    districts_gdf, _ = load_administrative_boundaries()
    preds_df = pd.read_csv(PROCESSED_DIR / "flood_dataset.csv")
    analyzed_ids = set(preds_df["shapeID"].tolist())
    dists_sub = districts_gdf[districts_gdf["shapeID"].isin(analyzed_ids)][["shapeID", "shapeName", "geometry"]].copy()

    pts = gpd.GeoDataFrame(
        ppl,
        geometry=gpd.points_from_xy(ppl["longitude"], ppl["latitude"]),
        crs=CRS_GEO,
    )
    joined = gpd.sjoin(pts, dists_sub, how="inner", predicate="within").drop(columns=["index_right", "geometry"])
    joined = joined.drop_duplicates(subset=["geonameid"]).copy()

    # Sample up to max_per_district villages per district (prioritize distinct spatial spread + named settlements)
    joined["sort_pop"] = joined["population"].fillna(0)
    sampled_parts = []
    for _, grp in joined.groupby("shapeID"):
        if len(grp) <= max_per_district:
            sampled_parts.append(grp)
        else:
            # Keep top populated place + evenly spaced geographic quantiles inside district
            top_row = grp.sort_values("sort_pop", ascending=False).head(1)
            rest = grp.drop(top_row.index).sort_values(["latitude", "longitude"])
            idx_pick = np.linspace(0, len(rest) - 1, max_per_district - 1, dtype=int)
            sampled_parts.append(pd.concat([top_row, rest.iloc[idx_pick]]))

    villages = pd.concat(sampled_parts, ignore_index=True)

    # Enrich with district metadata (state, slope, land_cover) + exact village river_distance_km + NASA POWER rainfall
    dist_meta = preds_df[["shapeID", "district_name", "state_name", "slope_deg", "land_cover"]].drop_duplicates("shapeID")
    villages = villages.merge(dist_meta, on="shapeID", how="left")
    villages["elevation_m"] = villages["dem"].clip(lower=0).astype(float)

    grid_df = pd.read_csv(PROCESSED_DIR / "nasa_power_india_grid.csv")
    villages = attach_nasa_power_rainfall(villages, grid_df)
    villages["river_distance_km"] = compute_river_distance(villages)

    # Score with primary trained model (preserve existing artifact)
    primary_path = MODELS_DIR / "xgboost.joblib"
    if not primary_path.exists():
        primary_path = MODELS_DIR / "random_forest.joblib"
    model = joblib.load(primary_path)
    probs = model.predict_proba(villages[FEATURE_COLUMNS])[:, 1]
    villages["susceptibility_score"] = np.round(probs.astype(float), 4)
    villages["risk_category"] = classify_risk_series(probs)
    villages["risk_color"] = [RISK_COLORS.get(r, "#607D8B") for r in villages["risk_category"]]

    keep_cols = [
        "geonameid",
        "name",
        "feature_code",
        "shapeID",
        "district_name",
        "state_name",
        "latitude",
        "longitude",
        "elevation_m",
        "slope_deg",
        "rainfall_mm",
        "river_distance_km",
        "land_cover",
        "population",
        "susceptibility_score",
        "risk_category",
        "risk_color",
    ]
    out = villages[keep_cols].sort_values(["state_name", "district_name", "name"]).reset_index(drop=True)
    out.to_csv(out_path, index=False)
    logger.info("Built village GIS layer with %d real villages across %d districts.", len(out), out["shapeID"].nunique())
    return out


def compute_dynamic_realtime_risk(
    baseline_score: float,
    precip_7d_mm: float | None = None,
    current_precip_mm: float | None = None,
    river_discharge_m3s: float | None = None,
) -> dict[str, Any]:
    """Combine static ML susceptibility with live rainfall/discharge signals into an educational dynamic score."""
    rain_boost = 0.0
    if precip_7d_mm is not None and precip_7d_mm > 0:
        # Smooth saturation: 100 mm in 7 days -> ~+0.12; 250+ mm -> capped at +0.20
        rain_boost += min(0.20, (precip_7d_mm / 150.0) * 0.15)
    if current_precip_mm is not None and current_precip_mm > 2.0:
        rain_boost += min(0.08, (current_precip_mm / 25.0) * 0.08)

    discharge_boost = 0.0
    if river_discharge_m3s is not None and river_discharge_m3s > 100.0:
        # Log-scaled discharge indicator above 100 m^3/s
        discharge_boost = min(0.10, float(np.log10(river_discharge_m3s / 100.0)) * 0.05)

    dynamic_score = float(np.clip(baseline_score + rain_boost + discharge_boost, 0.0, 1.0))
    return {
        "baseline_score": round(float(baseline_score), 4),
        "dynamic_score": round(dynamic_score, 4),
        "dynamic_risk": classify_risk_level(dynamic_score),
        "weather_modifier": round(rain_boost + discharge_boost, 4),
    }


def fetch_live_flood_conditions(latitude: float, longitude: float) -> dict[str, Any]:
    """Query Open-Meteo Weather and GloFAS Flood APIs for real-time precipitation & river discharge."""
    result: dict[str, Any] = {
        "available": False,
        "current_precip_mm": None,
        "today_rain_mm": None,
        "forecast_7d_rain_mm": None,
        "daily_dates": [],
        "daily_rain_mm": [],
        "river_discharge_m3s": None,
        "river_discharge_max_7d": None,
    }
    try:
        w_resp = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": round(float(latitude), 4),
                "longitude": round(float(longitude), 4),
                "current": "precipitation,rain",
                "daily": "precipitation_sum,rain_sum",
                "timezone": "Asia/Kolkata",
                "forecast_days": 7,
            },
            timeout=10,
        )
        if w_resp.status_code == 200:
            wj = w_resp.json()
            curr = wj.get("current", {})
            daily = wj.get("daily", {})
            sums = [float(x) if x is not None else 0.0 for x in daily.get("precipitation_sum", [])]
            result["available"] = True
            result["current_precip_mm"] = float(curr.get("precipitation") or 0.0)
            result["today_rain_mm"] = sums[0] if sums else 0.0
            result["forecast_7d_rain_mm"] = round(float(sum(sums)), 2)
            result["daily_dates"] = daily.get("time", [])
            result["daily_rain_mm"] = sums
    except Exception:
        pass

    try:
        f_resp = requests.get(
            "https://flood-api.open-meteo.com/v1/flood",
            params={
                "latitude": round(float(latitude), 4),
                "longitude": round(float(longitude), 4),
                "daily": "river_discharge,river_discharge_max",
                "forecast_days": 7,
            },
            timeout=10,
        )
        if f_resp.status_code == 200:
            fj = f_resp.json().get("daily", {})
            q_vals = [float(x) for x in fj.get("river_discharge", []) if x is not None]
            q_max = [float(x) for x in fj.get("river_discharge_max", []) if x is not None]
            if q_vals:
                result["river_discharge_m3s"] = round(q_vals[0], 2)
                result["river_discharge_max_7d"] = round(max(q_max or q_vals), 2)
                result["available"] = True
    except Exception:
        pass

    return result


def lookup_clicked_area(
    click_lat: float,
    click_lon: float,
    preds_df: pd.DataFrame,
    dist_geo: gpd.GeoDataFrame | None,
    villages_df: pd.DataFrame | None,
) -> dict[str, Any]:
    """Resolve a clicked map coordinate to its enclosing district polygon and nearest village."""
    matched_district = None
    if dist_geo is not None and len(dist_geo) > 0:
        pt = Point(click_lon, click_lat)
        hits = dist_geo[dist_geo.geometry.contains(pt)]
        if len(hits) > 0:
            hit_id = hits.iloc[0]["shapeID"]
            sub = preds_df[preds_df["shapeID"] == hit_id]
            if len(sub) > 0:
                matched_district = sub.iloc[0]

    if matched_district is None and len(preds_df) > 0:
        d2 = (preds_df["latitude"] - click_lat) ** 2 + (preds_df["longitude"] - click_lon) ** 2
        matched_district = preds_df.loc[d2.idxmin()]

    nearest_village = None
    if villages_df is not None and len(villages_df) > 0:
        v_sub = villages_df
        if matched_district is not None:
            same_dist = villages_df[villages_df["shapeID"] == matched_district["shapeID"]]
            if len(same_dist) > 0:
                v_sub = same_dist
        vd2 = (v_sub["latitude"] - click_lat) ** 2 + (v_sub["longitude"] - click_lon) ** 2
        nearest_village = v_sub.loc[vd2.idxmin()]

    return {
        "district_row": matched_district,
        "village_row": nearest_village,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    v = build_india_villages_layer()
    print(f"Villages generated: {v.shape}, risk counts: {v['risk_category'].value_counts().to_dict()}")
