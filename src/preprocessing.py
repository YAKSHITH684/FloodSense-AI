"""Data cleaning, integration, and preprocessing pipeline for FloodSense AI."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    DISTRICT_ALIASES,
    FLOOD_AREA_THRESHOLD_PCT,
    IFI_RAW_DIR,
    INDOFLOODS_RAW_DIR,
    PROCESSED_DIR,
    STATE_TO_MACRO_REGION,
)
from src.data_collection import build_base_environmental_cache
from src.gis_analysis import compute_river_distance, load_administrative_boundaries, perform_spatial_join


def normalize_name(value: object) -> str:
    """Normalize district or state name for deterministic matching."""
    text = str(value).lower().strip()
    text = text.replace("&", "and").replace("*", "")
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _build_ifi_district_summary() -> pd.DataFrame:
    """Aggregate historical IMD flood events, satellite inundation, severity, and impacts by district."""
    ifi = pd.read_csv(IFI_RAW_DIR / "India_Flood_Inventory_v3.csv")
    dfa = pd.read_csv(IFI_RAW_DIR / "District_FloodedArea.csv")
    dfsi = pd.read_csv(IFI_RAW_DIR / "DFSI.csv").rename(columns={"Unnamed: 0": "Dist_Name"})
    dfi = pd.read_csv(IFI_RAW_DIR / "District_FloodImpact.csv")

    # Explode comma-separated districts in historical IMD inventory (1967-2023)
    ifi_exp = ifi[["UEI", "Start Date", "Main Cause", "Districts", "State", "Event Source"]].dropna(subset=["Districts"]).copy()
    ifi_exp["dist_item"] = ifi_exp["Districts"].str.split(",")
    ifi_exp = ifi_exp.explode("dist_item")
    ifi_exp["dist_key"] = ifi_exp["dist_item"].map(normalize_name)
    ifi_exp["dist_key"] = ifi_exp["dist_key"].replace(DISTRICT_ALIASES)
    ifi_exp["parsed_date"] = pd.to_datetime(ifi_exp["Start Date"], dayfirst=True, errors="coerce")

    imd_agg = (
        ifi_exp.groupby("dist_key", as_index=False)
        .agg(
            imd_events=("UEI", "count"),
            earliest_flood_date=("parsed_date", "min"),
            latest_flood_date=("parsed_date", "max"),
            primary_cause=("Main Cause", lambda s: s.mode().iloc[0] if not s.mode().empty else "flood"),
        )
    )

    dfa["dist_key"] = dfa["Dist_Name"].map(normalize_name).replace(DISTRICT_ALIASES)
    dfsi["dist_key"] = dfsi["Dist_Name"].map(normalize_name).replace(DISTRICT_ALIASES)
    dfsi["state_key"] = dfsi["State_Name"].map(normalize_name)
    dfi["dist_key"] = dfi["Dist_Name"].map(normalize_name).replace(DISTRICT_ALIASES)

    # Deduplicate impact/severity tables cleanly per (dist_key, state_key)
    dfsi_clean = dfsi[["dist_key", "state_key", "State_Name", "DFSI"]].drop_duplicates(subset=["dist_key", "state_key"])
    dfi_clean = dfi[["dist_key", "Human_fatality", "Human_injured", "Population", "Mean_Flood_Duration"]].drop_duplicates(subset=["dist_key"])

    merged = dfa.merge(dfsi_clean, on="dist_key", how="left")
    merged = merged.merge(dfi_clean, on="dist_key", how="left")
    merged = merged.merge(imd_agg, on="dist_key", how="left")
    merged["imd_events"] = merged["imd_events"].fillna(0).astype(int)
    return merged


def build_indofloods_events_dataset() -> pd.DataFrame:
    """Build event-level INDOFLOODS flood severity dataset (Flood vs Severe Flood, 4,548 CWC events).

    Excludes Peak Flood Level & Peak Discharge to prevent target leakage because CWC classifies
    'Severe Flood' based on peak water-level exceedance above danger level.
    """
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    fe = pd.read_csv(INDOFLOODS_RAW_DIR / "floodevents_indofloods.csv")
    pr = pd.read_csv(INDOFLOODS_RAW_DIR / "precipitation_variables_indofloods.csv")
    cc = pd.read_csv(INDOFLOODS_RAW_DIR / "catchment_characteristics_indofloods.csv")
    meta = pd.read_csv(INDOFLOODS_RAW_DIR / "metadata_indofloods.csv")

    fe["GaugeID"] = fe["EventID"].str.rsplit("-", n=1).str[0]
    cc_cols = [
        "GaugeID",
        "Drainage Area",
        "Catchment Relief",
        "Sinuosity Index",
        "Drainage Density",
        "Annual Mean Temperature",
        "Annual Precipitation",
        "Population Density",
        "Land cover",
    ]
    meta_cols = ["GaugeID", "State", "Basin", "Latitude", "Longitude"]

    merged = (
        fe[["EventID", "GaugeID", "Event Duration (days)", "Time to Peak (days)", "Recession Time (day)", "Flood Type"]]
        .merge(pr, on="EventID", how="inner")
        .merge(cc[cc_cols], on="GaugeID", how="inner")
        .merge(meta[meta_cols], on="GaugeID", how="left")
    )

    events_df = pd.DataFrame(
        {
            "event_id": merged["EventID"],
            "gauge_id": merged["GaugeID"],
            "state_name": merged["State"].fillna("Unknown"),
            "basin": merged["Basin"].fillna("Unknown"),
            "latitude": merged["Latitude"].astype(float),
            "longitude": merged["Longitude"].astype(float),
            "event_duration_days": merged["Event Duration (days)"].astype(float),
            "time_to_peak_days": merged["Time to Peak (days)"].astype(float),
            "recession_time_days": merged["Recession Time (day)"].astype(float),
            "precip_1d_mm": np.round(merged["T1d"].astype(float), 2),
            "precip_3d_mm": np.round(merged["T3d"].astype(float), 2),
            "precip_5d_mm": np.round(merged["T5d"].astype(float), 2),
            "precip_7d_mm": np.round(merged["T7d"].astype(float), 2),
            "precip_10d_mm": np.round(merged["T10d"].astype(float), 2),
            "drainage_area_km2": np.round(merged["Drainage Area"].astype(float), 2),
            "catchment_relief_m": merged["Catchment Relief"].astype(float),
            "sinuosity_index": np.round(merged["Sinuosity Index"].astype(float), 3),
            "drainage_density": np.round(merged["Drainage Density"].astype(float), 6),
            "annual_mean_temp_c": np.round(merged["Annual Mean Temperature"].astype(float), 2),
            "annual_precip_mm": np.round(merged["Annual Precipitation"].astype(float), 2),
            "population_density": np.round(merged["Population Density"].astype(float), 2),
            "land_cover": merged["Land cover"].fillna("No dominant class"),
            "severe_flood_label": (merged["Flood Type"] == "Severe Flood").astype(int),
        }
    )
    events_df = events_df.dropna(subset=["latitude", "longitude", "severe_flood_label"]).reset_index(drop=True)
    events_df.to_csv(PROCESSED_DIR / "indofloods_events_dataset.csv", index=False)
    return events_df


def clean_coordinate_records(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows with missing, out-of-India-bounds, or duplicate coordinates."""
    cleaned = df.dropna(subset=["latitude", "longitude"]).copy()
    cleaned["latitude"] = pd.to_numeric(cleaned["latitude"], errors="coerce")
    cleaned["longitude"] = pd.to_numeric(cleaned["longitude"], errors="coerce")
    cleaned = cleaned.dropna(subset=["latitude", "longitude"]).copy()
    valid_bounds = (
        cleaned["latitude"].between(6.0, 38.0)
        & cleaned["longitude"].between(68.0, 98.0)
    )
    cleaned = cleaned.loc[valid_bounds].copy()
    if "shapeID" in cleaned.columns:
        cleaned = cleaned.drop_duplicates(subset=["shapeID"])
    return cleaned.drop_duplicates(subset=["latitude", "longitude"]).reset_index(drop=True)


def run_preprocessing(force_refresh_env: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Clean, integrate, and preprocess district observations and INDOFLOODS validation gauges."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    dist_env, gauge_env = build_base_environmental_cache(force_refresh=force_refresh_env)
    ifi_summary = _build_ifi_district_summary()

    dist_env = dist_env.copy()
    dist_env["dist_key"] = dist_env["district_geo"].map(normalize_name)
    dist_env["state_key"] = dist_env["state_geo"].map(normalize_name)

    # First pass: exact (dist_key, state_key) match to disambiguate duplicate Indian district names
    ifi_with_state = ifi_summary[ifi_summary["state_key"].notna()].drop_duplicates(subset=["dist_key", "state_key"])
    m1 = dist_env.merge(ifi_with_state, on=["dist_key", "state_key"], how="inner", suffixes=("", "_ifi"))

    # Second pass: match remaining districts by unambiguous dist_key
    remaining_env = dist_env[~dist_env["shapeID"].isin(m1["shapeID"])].copy()
    ifi_unmatched = ifi_summary.drop_duplicates(subset=["dist_key"], keep="first")
    m2 = remaining_env.merge(ifi_unmatched, on="dist_key", how="inner", suffixes=("", "_ifi"))

    combined = pd.concat([m1, m2], ignore_index=True)
    raw_matched_count = len(combined)

    # Coordinate validity & duplicate removal (FR-04)
    combined = clean_coordinate_records(combined)
    dedup_count = len(combined)

    # Spatial river distance in projected CRS EPSG:7755
    combined["river_distance_km"] = compute_river_distance(combined)

    # Audit missing values before imputation (FR-03)
    numeric_check_cols = ["elevation_m", "slope_deg", "rainfall_mm", "river_distance_km"]
    missing_before = {col: int(combined[col].isna().sum()) for col in numeric_check_cols + ["land_cover"]}

    # Impute rare missing elevation/slope using state median then national median
    for col in ["elevation_m", "slope_deg", "rainfall_mm"]:
        if combined[col].isna().any():
            combined[col] = combined[col].fillna(combined.groupby("state_geo")[col].transform("median"))
            combined[col] = combined[col].fillna(combined[col].median())

    if (combined["land_cover"] == "Unknown").any() or combined["land_cover"].isna().any():
        combined["land_cover"] = combined["land_cover"].fillna("Unknown")

    missing_after = {col: int(combined[col].isna().sum()) for col in numeric_check_cols + ["land_cover"]}

    # Standardize columns and target label
    combined = combined.rename(
        columns={
            "district_geo": "district_name",
            "state_geo": "state_name",
            "Percent_Flooded_Area": "percent_flooded_area",
            "Parmanent_Water": "permanent_water_pct",
            "Corrected_Percent_Flooded_Area": "corrected_percent_flooded_area",
            "DFSI": "dfsi",
            "Human_fatality": "human_fatality",
            "Human_injured": "human_injured",
            "Population": "population",
            "Mean_Flood_Duration": "mean_flood_duration",
        }
    )

    combined["flood_label"] = (combined["corrected_percent_flooded_area"] >= FLOOD_AREA_THRESHOLD_PCT).astype(int)
    combined["location_name"] = combined["district_name"] + ", " + combined["state_name"]
    combined["macro_region"] = combined["state_name"].map(STATE_TO_MACRO_REGION).fillna("Central Plateau")
    combined["data_source"] = "India Flood Inventory v3 & IFI-Impacts (IMD / DFO Satellite) + NASA POWER + Copernicus DEM + ESA WorldCover"
    combined["event_date_range"] = (
        combined["earliest_flood_date"].dt.strftime("%Y-%m-%d").fillna("2000-01-01")
        + " to "
        + combined["latest_flood_date"].dt.strftime("%Y-%m-%d").fillna("2023-12-31")
    )

    # Select clean ordered columns
    keep_cols = [
        "shapeID",
        "location_name",
        "district_name",
        "state_name",
        "macro_region",
        "latitude",
        "longitude",
        "elevation_m",
        "slope_deg",
        "rainfall_mm",
        "monsoon_rainfall_mm",
        "river_distance_km",
        "land_cover_code",
        "land_cover",
        "flood_label",
        "corrected_percent_flooded_area",
        "percent_flooded_area",
        "permanent_water_pct",
        "imd_events",
        "dfsi",
        "mean_flood_duration",
        "human_fatality",
        "population",
        "primary_cause",
        "event_date_range",
        "data_source",
    ]
    dataset = combined[keep_cols].sort_values(["state_name", "district_name"]).reset_index(drop=True)
    dataset.to_csv(PROCESSED_DIR / "flood_dataset.csv", index=False)

    # Preprocess 155 Open INDOFLOODS CWC flood gauge stations (external hydrological validation)
    fe = pd.read_csv(INDOFLOODS_RAW_DIR / "floodevents_indofloods.csv")
    fe["gauge_id"] = fe["EventID"].str.rsplit("-", n=1).str[0]
    fe_agg = (
        fe.groupby("gauge_id", as_index=False)
        .agg(
            cwc_flood_events=("EventID", "count"),
            severe_flood_events=("Flood Type", lambda s: int((s == "Severe Flood").sum())),
            max_peak_level_m=("Peak Flood Level (m)", "max"),
            mean_event_duration_days=("Event Duration (days)", "mean"),
        )
    )
    gauges = gauge_env.merge(fe_agg, on="gauge_id", how="left")
    gauges["river_distance_km"] = compute_river_distance(gauges)
    for col in ["elevation_m", "slope_deg", "rainfall_mm"]:
        gauges[col] = gauges[col].fillna(gauges[col].median())

    districts_gdf, states_gdf = load_administrative_boundaries()
    gauges_joined = perform_spatial_join(gauges, districts=districts_gdf, states=states_gdf)
    gauges_out = pd.DataFrame(gauges_joined.drop(columns="geometry"))
    gauges_out["flood_label"] = 1
    gauges_out["data_source"] = "INDOFLOODS (IIT Delhi / Central Water Commission)"
    gauges_out.to_csv(PROCESSED_DIR / "indofloods_validation.csv", index=False)

    events_df = build_indofloods_events_dataset()

    audit = {
        "total_geo_districts": int(len(dist_env)),
        "total_ifi_districts": int(len(ifi_summary)),
        "raw_matched_rows": int(raw_matched_count),
        "after_dedup_and_bounds_rows": int(dedup_count),
        "duplicates_or_invalid_removed": int(raw_matched_count - dedup_count),
        "missing_before_imputation": missing_before,
        "missing_after_imputation": missing_after,
        "flood_label_counts": {str(k): int(v) for k, v in dataset["flood_label"].value_counts().to_dict().items()},
        "flood_area_threshold_pct": FLOOD_AREA_THRESHOLD_PCT,
        "indofloods_open_gauges": int(len(gauges_out)),
        "indofloods_restricted_excluded": 59,
        "indofloods_events_rows": int(len(events_df)),
    }
    (PROCESSED_DIR / "preprocessing_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return dataset, gauges_out, audit


if __name__ == "__main__":
    ds, g, aud = run_preprocessing()
    print("Preprocessing Audit:", json.dumps(aud, indent=2))
    print("Dataset head:\n", ds[["location_name", "elevation_m", "slope_deg", "rainfall_mm", "river_distance_km", "land_cover", "flood_label"]].head(5))
