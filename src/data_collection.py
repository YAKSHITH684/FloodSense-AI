"""Reproducible data download and environmental feature extraction for FloodSense AI.

Sources integrated:
- India Flood Inventory (IFI v3 & IFI-Impacts, HydroSense Lab / IIT Delhi, Zenodo 10.5281/zenodo.4742142)
- INDOFLOODS (HydroSense Lab / IIT Delhi & CWC, Zenodo 10.5281/zenodo.14584654)
- geoBoundaries IND ADM1/ADM2 (William & Mary geoLab, CC BY 4.0)
- Natural Earth 10m Rivers & Lake Centerlines (Public Domain)
- NASA POWER Climatology & Daily Precipitation API (PRECTOTCORR)
- Copernicus DEM GLO-30 / GLO-90 Cloud-Optimized GeoTIFFs (AWS Open Data)
- ESA WorldCover 10m v200 Cloud-Optimized GeoTIFFs (AWS Open Data, CC BY 4.0)
"""

from __future__ import annotations

import logging
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import rasterio
import requests
from rasterio.windows import Window

from src.config import (
    GIS_RAW_DIR,
    IFI_RAW_DIR,
    INDOFLOODS_RAW_DIR,
    PROCESSED_DIR,
    WORLDCOVER_CLASSES,
)

logger = logging.getLogger(__name__)

ZENODO_IFI_RECORD = "https://zenodo.org/api/records/16994648"
ZENODO_INDOFLOODS_RECORD = "https://zenodo.org/api/records/14584654"

GIS_URLS = {
    "india_districts.geojson": "https://github.com/wmgeolab/geoBoundaries/raw/9469f09/releaseData/gbOpen/IND/ADM2/geoBoundaries-IND-ADM2_simplified.geojson",
    "india_states.geojson": "https://github.com/wmgeolab/geoBoundaries/raw/9469f09/releaseData/gbOpen/IND/ADM1/geoBoundaries-IND-ADM1_simplified.geojson",
    "ne_10m_rivers.geojson": "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_rivers_lake_centerlines.geojson",
}


def download_zenodo_record(record_api_url: str, dest_dir: Path) -> None:
    """Download all files from a Zenodo record API URL into dest_dir if missing."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    resp = requests.get(record_api_url, timeout=45)
    resp.raise_for_status()
    for f_info in resp.json().get("files", []):
        target = dest_dir / f_info["key"]
        if target.exists() and target.stat().st_size > 0:
            continue
        file_resp = requests.get(f_info["links"]["self"], timeout=120)
        file_resp.raise_for_status()
        target.write_bytes(file_resp.content)


def ensure_raw_datasets() -> None:
    """Ensure IFI, INDOFLOODS, and GIS raw datasets exist locally."""
    IFI_RAW_DIR.mkdir(parents=True, exist_ok=True)
    INDOFLOODS_RAW_DIR.mkdir(parents=True, exist_ok=True)
    GIS_RAW_DIR.mkdir(parents=True, exist_ok=True)

    ifi_expected = ["India_Flood_Inventory_v3.csv", "District_FloodedArea.csv", "DFSI.csv", "District_FloodImpact.csv"]
    if not all((IFI_RAW_DIR / fn).exists() for fn in ifi_expected):
        download_zenodo_record(ZENODO_IFI_RECORD, IFI_RAW_DIR)

    indo_expected = ["metadata_indofloods.csv", "floodevents_indofloods.csv", "catchment_characteristics_indofloods.csv"]
    if not all((INDOFLOODS_RAW_DIR / fn).exists() for fn in indo_expected):
        download_zenodo_record(ZENODO_INDOFLOODS_RECORD, INDOFLOODS_RAW_DIR)

    for fn, url in GIS_URLS.items():
        target = GIS_RAW_DIR / fn
        if not target.exists() or target.stat().st_size == 0:
            r = requests.get(url, timeout=90)
            r.raise_for_status()
            target.write_bytes(r.content)


def fetch_nasa_power_india_grid(force_refresh: bool = False) -> pd.DataFrame:
    """Fetch NASA POWER climatology precipitation grid (0.5 x 0.625 deg) covering India."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / "nasa_power_india_grid.csv"
    if out_path.exists() and not force_refresh:
        return pd.read_csv(out_path)

    lat_boxes = [(6, 15), (15, 24), (24, 33), (33, 38)]
    lon_boxes = [(68, 78), (78, 88), (88, 98)]

    rows = []
    for lat_min, lat_max in lat_boxes:
        for lon_min, lon_max in lon_boxes:
            url = (
                "https://power.larc.nasa.gov/api/temporal/climatology/regional?"
                f"parameters=PRECTOTCORR&community=AG&latitude-min={lat_min}&latitude-max={lat_max}"
                f"&longitude-min={lon_min}&longitude-max={lon_max}&format=JSON"
            )
            r = requests.get(url, timeout=45)
            r.raise_for_status()
            for feat in r.json().get("features", []):
                lon, lat = feat["geometry"]["coordinates"][:2]
                p = feat["properties"]["parameter"]["PRECTOTCORR"]
                ann_mm = float(p["ANN"]) * 365.25
                jjas_mm = (
                    float(p["JUN"]) * 30.0
                    + float(p["JUL"]) * 31.0
                    + float(p["AUG"]) * 31.0
                    + float(p["SEP"]) * 30.0
                )
                rows.append(
                    {
                        "grid_lat": round(float(lat), 4),
                        "grid_lon": round(float(lon), 4),
                        "rainfall_mm": round(ann_mm, 2),
                        "monsoon_rainfall_mm": round(jjas_mm, 2),
                        "daily_mean_mm": float(p["ANN"]),
                    }
                )

    grid_df = pd.DataFrame(rows).drop_duplicates(subset=["grid_lat", "grid_lon"]).reset_index(drop=True)
    grid_df.to_csv(out_path, index=False)
    return grid_df


def attach_nasa_power_rainfall(df: pd.DataFrame, grid_df: pd.DataFrame) -> pd.DataFrame:
    """Attach nearest NASA POWER climatology grid rainfall (annual & JJAS monsoon) via IDW/nearest."""
    grid_coords = np.radians(grid_df[["grid_lat", "grid_lon"]].to_numpy())
    pts_coords = np.radians(df[["latitude", "longitude"]].to_numpy())

    # Vectorized great-circle approximation for nearest 4 grid points (inverse distance weighted)
    dlat = pts_coords[:, 0:1] - grid_coords[:, 0:1].T
    dlon = pts_coords[:, 1:2] - grid_coords[:, 1:2].T
    a = np.sin(dlat / 2.0) ** 2 + np.cos(pts_coords[:, 0:1]) * np.cos(grid_coords[:, 0:1].T) * np.sin(dlon / 2.0) ** 2
    dist_km = 6371.0 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

    nearest_4 = np.argsort(dist_km, axis=1)[:, :4]
    d4 = np.take_along_axis(dist_km, nearest_4, axis=1)
    weights = 1.0 / np.maximum(d4, 0.1) ** 2
    weights = weights / weights.sum(axis=1, keepdims=True)

    ann_vals = grid_df["rainfall_mm"].to_numpy()[nearest_4]
    jjas_vals = grid_df["monsoon_rainfall_mm"].to_numpy()[nearest_4]

    out = df.copy()
    out["rainfall_mm"] = np.round((ann_vals * weights).sum(axis=1), 2)
    out["monsoon_rainfall_mm"] = np.round((jjas_vals * weights).sum(axis=1), 2)
    return out


def _copernicus_tile_url(lat_deg: int, lon_deg: int, res: int = 30) -> str:
    ns = "N" if lat_deg >= 0 else "S"
    ew = "E" if lon_deg >= 0 else "W"
    arc = 10 if res == 30 else 30
    bucket = "copernicus-dem-30m" if res == 30 else "copernicus-dem-90m"
    stem = f"Copernicus_DSM_COG_{arc}_{ns}{abs(lat_deg):02d}_00_{ew}{abs(lon_deg):03d}_00_DEM"
    return f"https://{bucket}.s3.amazonaws.com/{stem}/{stem}.tif"


def _extract_dem_tile(tile_key: tuple[int, int], pts: list[tuple[int, float, float]]) -> list[tuple[int, float, float]]:
    """Read Copernicus DEM 30m (fallback 90m) elevation & Horn 3x3 slope for points in one 1x1 deg tile."""
    lat_deg, lon_deg = tile_key
    results: list[tuple[int, float, float]] = []

    for res in (30, 90):
        url = _copernicus_tile_url(lat_deg, lon_deg, res=res)
        try:
            with rasterio.Env(AWS_NO_SIGN_REQUEST="YES", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
                with rasterio.open(url) as src:
                    res_x_deg, res_y_deg = src.res
                    for idx, lat, lon in pts:
                        row, col = src.index(lon, lat)
                        row_c = int(np.clip(row, 1, src.height - 2))
                        col_c = int(np.clip(col, 1, src.width - 2))
                        z = src.read(1, window=Window(col_c - 1, row_c - 1, 3, 3)).astype(float)
                        if src.nodata is not None:
                            z = np.where(z == src.nodata, np.nan, z)
                        elev = float(np.nanmean(z)) if np.isnan(z[1, 1]) else float(z[1, 1])
                        if np.isnan(elev):
                            results.append((idx, np.nan, np.nan))
                            continue

                        dy_m = 111320.0 * res_y_deg
                        dx_m = 111320.0 * math.cos(math.radians(lat)) * res_x_deg
                        z_fill = np.where(np.isnan(z), elev, z)
                        dz_dx = ((z_fill[0, 2] + 2 * z_fill[1, 2] + z_fill[2, 2]) - (z_fill[0, 0] + 2 * z_fill[1, 0] + z_fill[2, 0])) / (8.0 * dx_m)
                        dz_dy = ((z_fill[2, 0] + 2 * z_fill[2, 1] + z_fill[2, 2]) - (z_fill[0, 0] + 2 * z_fill[0, 1] + z_fill[0, 2])) / (8.0 * dy_m)
                        slope_deg = float(np.degrees(np.arctan(np.hypot(dz_dx, dz_dy))))
                        results.append((idx, round(elev, 2), round(slope_deg, 3)))
                    return results
        except Exception:
            continue

    # Fallback: OpenTopoData Mapzen/SRTM if Copernicus ocean-edge tile is missing
    for idx, lat, lon in pts:
        results.append((idx, np.nan, np.nan))
    return results


def _worldcover_tile_url(sw_lat: int, sw_lon: int) -> str:
    ns = "N" if sw_lat >= 0 else "S"
    ew = "E" if sw_lon >= 0 else "W"
    return (
        "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
        f"ESA_WorldCover_10m_2021_v200_{ns}{abs(sw_lat):02d}{ew}{abs(sw_lon):03d}_Map.tif"
    )


def _extract_worldcover_tile(tile_key: tuple[int, int], pts: list[tuple[int, float, float]]) -> list[tuple[int, int, str]]:
    """Read ESA WorldCover 10m class for points inside a 3x3 degree tile."""
    sw_lat, sw_lon = tile_key
    url = _worldcover_tile_url(sw_lat, sw_lon)
    out: list[tuple[int, int, str]] = []
    try:
        with rasterio.Env(AWS_NO_SIGN_REQUEST="YES", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
            with rasterio.open(url) as src:
                for idx, lat, lon in pts:
                    row, col = src.index(lon, lat)
                    r0 = int(np.clip(row - 2, 0, src.height - 5))
                    c0 = int(np.clip(col - 2, 0, src.width - 5))
                    patch = src.read(1, window=Window(c0, r0, 5, 5))
                    center = int(patch[2, 2]) if patch.shape == (5, 5) else int(patch[0, 0])
                    if center == 0:
                        valid = patch[patch > 0]
                        if valid.size > 0:
                            vals, counts = np.unique(valid, return_counts=True)
                            center = int(vals[np.argmax(counts)])
                    label = WORLDCOVER_CLASSES.get(center, "Unknown")
                    out.append((idx, center, label))
                return out
    except Exception:
        for idx, _, _ in pts:
            out.append((idx, 0, "Unknown"))
        return out


def extract_copernicus_and_worldcover(df: pd.DataFrame, max_workers: int = 8) -> pd.DataFrame:
    """Extract Copernicus DEM elevation/slope and ESA WorldCover land cover for dataframe rows with latitude/longitude."""
    out = df.copy().reset_index(drop=True)

    # Group by 1x1 deg tiles for Copernicus DEM
    dem_groups: dict[tuple[int, int], list[tuple[int, float, float]]] = {}
    wc_groups: dict[tuple[int, int], list[tuple[int, float, float]]] = {}

    for idx, row in out.iterrows():
        lat = float(row["latitude"])
        lon = float(row["longitude"])
        dem_groups.setdefault((math.floor(lat), math.floor(lon)), []).append((idx, lat, lon))
        wc_groups.setdefault((int(math.floor(lat / 3.0) * 3), int(math.floor(lon / 3.0) * 3)), []).append((idx, lat, lon))

    elevations = np.full(len(out), np.nan)
    slopes = np.full(len(out), np.nan)
    lc_codes = np.zeros(len(out), dtype=int)
    lc_labels = ["Unknown"] * len(out)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_extract_dem_tile, k, v) for k, v in dem_groups.items()]
        for fut in as_completed(futs):
            for idx, elev, slope in fut.result():
                elevations[idx] = elev
                slopes[idx] = slope

    # Fill any missing coastal/island elevations via OpenTopoData Mapzen in batches of 50
    missing_idx = np.where(np.isnan(elevations))[0]
    if len(missing_idx) > 0:
        for start in range(0, len(missing_idx), 50):
            batch = missing_idx[start : start + 50]
            locs = "|".join(f"{out.loc[i, 'latitude']},{out.loc[i, 'longitude']}" for i in batch)
            try:
                r = requests.get(f"https://api.opentopodata.org/v1/mapzen?locations={locs}", timeout=20)
                if r.status_code == 200:
                    for i, res in zip(batch, r.json().get("results", [])):
                        if res.get("elevation") is not None:
                            elevations[i] = round(float(res["elevation"]), 2)
            except Exception:
                pass

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_extract_worldcover_tile, k, v) for k, v in wc_groups.items()]
        for fut in as_completed(futs):
            for idx, code, label in fut.result():
                lc_codes[idx] = code
                lc_labels[idx] = label

    out["elevation_m"] = elevations
    out["slope_deg"] = slopes
    out["land_cover_code"] = lc_codes
    out["land_cover"] = lc_labels
    return out


def fetch_recent_nasa_power_rainfall(latitude: float, longitude: float, days: int = 30) -> pd.DataFrame | None:
    """Fetch recent daily precipitation (mm/day) from NASA POWER for live explorer inspection."""
    end = pd.Timestamp.utcnow().normalize() - pd.Timedelta(days=5)
    start = end - pd.Timedelta(days=days)
    url = (
        "https://power.larc.nasa.gov/api/temporal/daily/point?"
        f"parameters=PRECTOTCORR&community=AG&longitude={longitude:.4f}&latitude={latitude:.4f}"
        f"&start={start.strftime('%Y%m%d')}&end={end.strftime('%Y%m%d')}&format=JSON"
    )
    try:
        r = requests.get(url, timeout=15)
        if r.status_code != 200:
            return None
        p = r.json()["properties"]["parameter"]["PRECTOTCORR"]
        df = pd.DataFrame(
            [{"date": pd.to_datetime(k, format="%Y%m%d"), "precip_mm_day": float(v)} for k, v in p.items() if v is not None and float(v) >= 0]
        )
        return df.sort_values("date").reset_index(drop=True)
    except Exception:
        return None


def build_base_environmental_cache(force_refresh: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build and cache environmental extractions for matched IFI districts and INDOFLOODS CWC gauges."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    dist_cache = PROCESSED_DIR / "environmental_extract_districts.csv"
    gauge_cache = PROCESSED_DIR / "environmental_extract_indofloods.csv"

    if dist_cache.exists() and gauge_cache.exists() and not force_refresh:
        return pd.read_csv(dist_cache), pd.read_csv(gauge_cache)

    ensure_raw_datasets()
    grid_df = fetch_nasa_power_india_grid(force_refresh=force_refresh)

    # Load district polygons & compute representative interior point in EPSG:4326
    import geopandas as gpd

    dists = gpd.read_file(GIS_RAW_DIR / "india_districts.geojson")
    states = gpd.read_file(GIS_RAW_DIR / "india_states.geojson")
    # Attach state name to each district via spatial join on district representative point
    dist_pts = dists.copy()
    dist_pts["rep_geom"] = dist_pts.geometry.representative_point()
    dist_pts = dist_pts.set_geometry("rep_geom")
    dist_with_state = gpd.sjoin(dist_pts, states[["shapeName", "geometry"]].rename(columns={"shapeName": "state_name"}), how="left", predicate="within")
    # Handle duplicate spatial join hits on state borders
    dist_with_state = dist_with_state[~dist_with_state.index.duplicated(keep="first")].copy()
    dist_with_state["latitude"] = dist_with_state.geometry.y.round(5)
    dist_with_state["longitude"] = dist_with_state.geometry.x.round(5)

    dist_coords = pd.DataFrame(
        {
            "shapeID": dist_with_state["shapeID"].values,
            "district_geo": dist_with_state["shapeName"].values,
            "state_geo": dist_with_state["state_name"].fillna("Unknown").values,
            "latitude": dist_with_state["latitude"].values,
            "longitude": dist_with_state["longitude"].values,
        }
    )

    logger.info("Extracting NASA POWER, Copernicus DEM, and ESA WorldCover for %d districts...", len(dist_coords))
    dist_env = attach_nasa_power_rainfall(dist_coords, grid_df)
    dist_env = extract_copernicus_and_worldcover(dist_env)
    dist_env.to_csv(dist_cache, index=False)

    # Extract for 155 Open INDOFLOODS CWC gauges (external validation set)
    meta = pd.read_csv(INDOFLOODS_RAW_DIR / "metadata_indofloods.csv")
    open_gauges = meta[meta["Privacy"] == "Open"].copy().reset_index(drop=True)
    gauge_df = pd.DataFrame(
        {
            "gauge_id": open_gauges["GaugeID"],
            "station": open_gauges["Station"],
            "river": open_gauges["River Name/ Tributory/ SubTributory"],
            "basin": open_gauges["Basin"],
            "state": open_gauges["State"],
            "latitude": open_gauges["Latitude"].astype(float),
            "longitude": open_gauges["Longitude"].astype(float),
            "start_date": open_gauges["Start_date"],
            "end_date": open_gauges["End_date"],
            "level_entries": open_gauges["Level_Entries"],
        }
    )
    logger.info("Extracting environmental features for %d INDOFLOODS gauges...", len(gauge_df))
    gauge_env = attach_nasa_power_rainfall(gauge_df, grid_df)
    gauge_env = extract_copernicus_and_worldcover(gauge_env)
    gauge_env.to_csv(gauge_cache, index=False)

    return dist_env, gauge_env


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    d, g = build_base_environmental_cache()
    print(f"Districts extracted: {d.shape}, missing elev: {d['elevation_m'].isna().sum()}, Unknown LC: {(d['land_cover']=='Unknown').sum()}")
    print(f"INDOFLOODS gauges extracted: {g.shape}, missing elev: {g['elevation_m'].isna().sum()}")
