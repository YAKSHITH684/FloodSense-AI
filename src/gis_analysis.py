"""GIS spatial operations for FloodSense AI using GeoPandas and Shapely.

Coordinate Reference Systems:
- Storage & web mapping: WGS 84 (EPSG:4326)
- Distance & area calculations: WGS 84 / India NSF LCC (EPSG:7755)
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.ops import unary_union

from src.config import CRS_GEO, CRS_PROJECTED, GIS_RAW_DIR, PROCESSED_DIR


def load_administrative_boundaries() -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Load India ADM2 (district) and ADM1 (state) boundary polygons in EPSG:4326."""
    districts = gpd.read_file(GIS_RAW_DIR / "india_districts.geojson").to_crs(CRS_GEO)
    states = gpd.read_file(GIS_RAW_DIR / "india_states.geojson").to_crs(CRS_GEO)
    return districts, states


def clip_and_save_india_rivers(states: gpd.GeoDataFrame | None = None) -> gpd.GeoDataFrame:
    """Clip Natural Earth 10m river centerlines to India's boundary and cache GeoJSON."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / "india_rivers_clipped.geojson"
    if out_path.exists():
        return gpd.read_file(out_path).to_crs(CRS_GEO)

    if states is None:
        states = gpd.read_file(GIS_RAW_DIR / "india_states.geojson").to_crs(CRS_GEO)
    rivers = gpd.read_file(GIS_RAW_DIR / "ne_10m_rivers.geojson").to_crs(CRS_GEO)
    india_poly = unary_union(states.geometry).buffer(0.1)
    clipped = gpd.clip(rivers, india_poly)
    clipped = clipped[~clipped.geometry.is_empty].copy()
    clipped[["name", "name_en", "scalerank", "geometry"]].to_file(out_path, driver="GeoJSON")
    return clipped


def compute_river_distance(df: pd.DataFrame, rivers: gpd.GeoDataFrame | None = None) -> np.ndarray:
    """Compute projected distance (km) from each (latitude, longitude) point to nearest river in EPSG:7755."""
    if rivers is None:
        rivers = clip_and_save_india_rivers()

    pts = gpd.GeoDataFrame(
        df[["latitude", "longitude"]].copy(),
        geometry=gpd.points_from_xy(df["longitude"], df["latitude"]),
        crs=CRS_GEO,
    ).to_crs(CRS_PROJECTED)

    rivers_proj = rivers.to_crs(CRS_PROJECTED)
    river_union = unary_union(rivers_proj.geometry)
    distances_m = pts.geometry.distance(river_union)
    return np.round(distances_m.to_numpy() / 1000.0, 3)


def compute_district_areas_km2(districts: gpd.GeoDataFrame) -> pd.Series:
    """Compute district polygon area in km^2 using projected CRS EPSG:7755."""
    proj = districts.to_crs(CRS_PROJECTED)
    return np.round(proj.geometry.area / 1e6, 2)


def perform_spatial_join(
    df: pd.DataFrame,
    districts: gpd.GeoDataFrame | None = None,
    states: gpd.GeoDataFrame | None = None,
) -> gpd.GeoDataFrame:
    """Perform mandatory spatial join between prediction points and administrative boundary polygons.

    Returns a GeoDataFrame in EPSG:4326 containing prediction coordinates, associated administrative
    region (district & state), district area (km^2), susceptibility score, and risk category.
    """
    if districts is None or states is None:
        districts, states = load_administrative_boundaries()

    pts = gpd.GeoDataFrame(
        df.copy(),
        geometry=gpd.points_from_xy(df["longitude"], df["latitude"]),
        crs=CRS_GEO,
    )

    dists_clean = districts[["shapeID", "shapeName", "geometry"]].copy()
    dists_clean["district_area_km2"] = compute_district_areas_km2(dists_clean).values
    dists_clean = dists_clean.rename(columns={"shapeName": "joined_district", "shapeID": "joined_shape_id"})

    joined = gpd.sjoin(pts, dists_clean, how="left", predicate="within")
    joined = joined[~joined.index.duplicated(keep="first")].drop(columns=["index_right"], errors="ignore")

    states_clean = states[["shapeName", "geometry"]].rename(columns={"shapeName": "joined_state"})
    joined = gpd.sjoin(joined, states_clean, how="left", predicate="within")
    joined = joined[~joined.index.duplicated(keep="first")].drop(columns=["index_right"], errors="ignore")

    # Nearest-polygon fallback for coastal/island points slightly outside simplified shoreline polygons
    missing_mask = joined["joined_district"].isna()
    if missing_mask.any():
        pts_missing = joined.loc[missing_mask, ["geometry"]].to_crs(CRS_PROJECTED)
        dists_proj = dists_clean.to_crs(CRS_PROJECTED)
        nearest = gpd.sjoin_nearest(pts_missing, dists_proj, how="left", distance_col="border_dist_m")
        nearest = nearest[~nearest.index.duplicated(keep="first")]
        for col in ["joined_district", "joined_shape_id", "district_area_km2"]:
            joined.loc[missing_mask, col] = nearest[col].values

    return joined.to_crs(CRS_GEO)


def build_district_choropleth_geojson(
    predictions_df: pd.DataFrame,
    districts: gpd.GeoDataFrame | None = None,
) -> gpd.GeoDataFrame:
    """Join point predictions onto administrative district polygons for interactive GIS mapping."""
    if districts is None:
        districts, _ = load_administrative_boundaries()

    pts_joined = perform_spatial_join(predictions_df, districts=districts)
    agg = (
        pts_joined.drop(columns="geometry")
        .groupby("joined_shape_id", as_index=False)
        .agg(
            predicted_probability=("susceptibility_score", "mean"),
            risk_category=("risk_category", "first"),
            elevation_m=("elevation_m", "mean"),
            slope_deg=("slope_deg", "mean"),
            rainfall_mm=("rainfall_mm", "mean"),
            river_distance_km=("river_distance_km", "mean"),
            land_cover=("land_cover", "first"),
            imd_events=("imd_events", "sum") if "imd_events" in pts_joined.columns else ("susceptibility_score", "count"),
            corrected_flooded_pct=("corrected_percent_flooded_area", "mean")
            if "corrected_percent_flooded_area" in pts_joined.columns
            else ("susceptibility_score", "mean"),
        )
    )

    merged = districts.merge(agg, left_on="shapeID", right_on="joined_shape_id", how="left")
    merged["district_area_km2"] = compute_district_areas_km2(merged).values
    return merged.to_crs(CRS_GEO)
