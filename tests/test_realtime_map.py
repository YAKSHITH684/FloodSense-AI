"""Tests for village-level GIS layer and real-time flood risk utilities."""

from __future__ import annotations

import geopandas as gpd
import pandas as pd
import pytest

from src.config import PROCESSED_DIR
from src.gis_analysis import load_administrative_boundaries
from src.realtime_map import (
    compute_dynamic_realtime_risk,
    get_available_gis_factors,
    lookup_clicked_area,
)


def test_dynamic_realtime_risk_bounds():
    low = compute_dynamic_realtime_risk(0.10, precip_7d_mm=0.0, current_precip_mm=0.0, river_discharge_m3s=50.0)
    assert low["dynamic_score"] == 0.10
    assert low["dynamic_risk"] == "Low"

    elevated = compute_dynamic_realtime_risk(0.55, precip_7d_mm=180.0, current_precip_mm=15.0, river_discharge_m3s=1200.0)
    assert 0.55 < elevated["dynamic_score"] <= 1.0
    assert elevated["dynamic_risk"] == "High"


def test_village_layer_and_click_lookup():
    v_path = PROCESSED_DIR / "india_villages.csv"
    p_path = PROCESSED_DIR / "flood_predictions.csv"
    c_path = PROCESSED_DIR / "indofloods_catchments.geojson"
    if not v_path.exists() or not p_path.exists():
        pytest.skip("Processed village or predictions layer missing.")

    villages = pd.read_csv(v_path)
    preds = pd.read_csv(p_path)
    assert len(villages) >= 3000
    assert {"name", "district_name", "state_name", "latitude", "longitude", "susceptibility_score", "risk_category"}.issubset(villages.columns)
    assert villages["susceptibility_score"].between(0.0, 1.0).all()

    dists, _ = load_administrative_boundaries()
    catchments = gpd.read_file(c_path) if c_path.exists() else None
    sample = preds.iloc[0]
    res = lookup_clicked_area(
        float(sample["latitude"]),
        float(sample["longitude"]),
        preds,
        dists,
        villages,
        catchments_geo=catchments,
    )
    assert res["district_row"] is not None
    assert res["village_row"] is not None
    assert "catchment_row" in res


def test_catchments_layer_and_available_gis_factors():
    d_path = PROCESSED_DIR / "district_susceptibility.geojson"
    c_path = PROCESSED_DIR / "indofloods_catchments.geojson"
    if not d_path.exists() or not c_path.exists():
        pytest.skip("Processed GeoJSON layers missing.")

    dist_geo = gpd.read_file(d_path)
    catch_geo = gpd.read_file(c_path)
    assert len(catch_geo) == 155
    assert str(catch_geo.crs).upper() == "EPSG:4326"
    assert not catch_geo.geometry.is_empty.any()
    assert {"gauge_id", "stream_order", "drainage_area_km2", "drainage_density_km_km2", "sinuosity_index"}.issubset(catch_geo.columns)
    assert (catch_geo["drainage_density_km_km2"].dropna() > 0).all()

    # Full dataset availability exposes all 9 factors
    full_factors = get_available_gis_factors(dist_geo, catch_geo)
    assert {
        "risk_category",
        "elevation_m",
        "slope_deg",
        "rainfall_mm",
        "river_distance_km",
        "land_cover",
        "drainage_density_km_km2",
        "stream_order",
        "sinuosity_index",
    }.issubset(full_factors.keys())

    # Without catchments, drainage factors disappear dynamically
    dist_only = get_available_gis_factors(dist_geo, None)
    assert "elevation_m" in dist_only
    assert "drainage_density_km_km2" not in dist_only

    # Point inside a catchment centroid resolves catchment_row
    sample_pt = catch_geo.iloc[0].geometry.representative_point()
    preds = pd.read_csv(PROCESSED_DIR / "flood_predictions.csv")
    hit = lookup_clicked_area(sample_pt.y, sample_pt.x, preds, dist_geo, None, catchments_geo=catch_geo)
    assert hit["catchment_row"] is not None


def test_build_folium_map_with_environmental_factors():
    d_path = PROCESSED_DIR / "district_susceptibility.geojson"
    c_path = PROCESSED_DIR / "indofloods_catchments.geojson"
    p_path = PROCESSED_DIR / "flood_predictions.csv"
    if not d_path.exists() or not c_path.exists() or not p_path.exists():
        pytest.skip("Processed GIS files missing.")

    from app import build_folium_map

    preds = pd.read_csv(p_path).head(20)
    dist_geo = gpd.read_file(d_path)
    catch_geo = gpd.read_file(c_path)
    factors = get_available_gis_factors(dist_geo, catch_geo)

    for key in ("risk_category", "elevation_m", "slope_deg", "rainfall_mm", "river_distance_km", "land_cover", "drainage_density_km_km2"):
        fmap = build_folium_map(
            df_filtered=preds,
            dist_geo=dist_geo,
            states_geo=None,
            rivers_geo=None,
            indo_df=None,
            villages_df=None,
            show_districts=True,
            show_states=False,
            show_rivers=False,
            show_villages=False,
            show_indofloods=False,
            catchments_geo=catch_geo,
            show_catchments=True,
            factor_spec=factors[key],
        )
        assert fmap is not None
