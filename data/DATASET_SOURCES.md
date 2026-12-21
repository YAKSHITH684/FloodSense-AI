# FloodSense AI – Dataset Sources & Attribution

All datasets used in **FloodSense AI** are authentic, open-access scientific or governmental archives. No synthetic or fabricated flood observations are used.

| Dataset | Role in FloodSense AI | Source & Citation | License | Spatial Resolution / Coverage | Coordinate Reference System (CRS) | Temporal Coverage |
|---|---|---|---|---|---|---|
| **India Flood Inventory (IFI v3 & IFI-Impacts)** | Historical flood event counts, dates, causes, satellite-corrected flooded area (`District_FloodedArea.csv`), severity (`DFSI.csv`), and impact metrics | HydroSense Lab, IIT Delhi & India Meteorological Department (IMD). [Zenodo DOI: 10.5281/zenodo.4742142](https://zenodo.org/doi/10.5281/zenodo.4742142); Saharia et al. (2021), *Natural Hazards*, 108, 619–633 | CC BY 4.0 (IFI) / CC BY-NC 4.0 (IFI-Impacts) | District-level across India (732 districts in `District_FloodedArea.csv`; 744 in `DFSI.csv`; 6,876 IMD event rows) | Matched via LGD / District Names to WGS 84 (`EPSG:4326`) | 1967–2023 (IMD inventory); 2000–2018 (satellite inundation) |
| **INDOFLOODS** | External hydrological validation across 155 Open Central Water Commission (CWC) river gauge stations (`floodevents_indofloods.csv`, `metadata_indofloods.csv`), event-level Six-Model Lab dataset (4,548 events), and 155-basin drainage pattern GIS layer (`catchment_characteristics_indofloods.csv`, `catchments_shapefiles_indofloods.zip` → `indofloods_catchments.geojson`) | Kuntla, S. K., & Saharia, M. (2025). *INDOFLOODS*, BAMS / [Zenodo DOI: 10.5281/zenodo.14584654](https://zenodo.org/records/14584654) | CC BY 4.0 | Point gauge stations (214 total; 155 Open gauges with observed flood exceedances; 59 Restricted gauges explicitly excluded to avoid false negatives) + 155 catchment polygons | WGS 84 (`EPSG:4326`) | Multi-decade station records (up to 1970–2020) |
| **geoBoundaries IND ADM1 & ADM2** | India state/UT (36) and district (735) administrative boundary polygons for GIS spatial joins & choropleth mapping | Runfola et al. (2020), *PLOS ONE*, geoBoundaries (`wmgeolab/geoBoundaries`) | CC BY 4.0 | Vector polygons covering India ADM1 & ADM2 | WGS 84 (`EPSG:4326`); projected to India NSF LCC (`EPSG:7755`) for area calculations | 2020–present |
| **Copernicus DEM GLO-30 (with GLO-90 fallback)** | Terrain elevation (m) and Horn 3×3 terrain slope (degrees) | European Space Agency / Copernicus Programme via AWS Open Data (`copernicus-dem-30m`) | Copernicus DEM License (free, open, attribution required) | 1 arcsecond (~30 m) global COG raster | WGS 84 (`EPSG:4326`, EGM2008 vertical datum) | 2011–2015 (TanDEM-X acquisition) |
| **NASA POWER Precipitation (`PRECTOTCORR`)** | Mean annual rainfall (mm/yr), JJAS monsoon rainfall (mm), and live 30-day Explorer daily rainfall | NASA Langley Research Center POWER Project (`power.larc.nasa.gov`, Agroclimatology community) | NASA Open Data (Public Domain / CC0) | 0.5° × 0.625° MERRA-2 meteorological grid | WGS 84 (`EPSG:4326`) | Climatology (2001–2020) & near-real-time daily |
| **ESA WorldCover 10m v200** | Land-use / land-cover (LULC) categorical classes (Cropland, Tree cover, Built-up, Permanent water, etc.) | European Space Agency WorldCover consortium (`esa-worldcover` AWS Open Data) | CC BY 4.0 | 10 m global COG raster | WGS 84 (`EPSG:4326`) | 2021 |
| **Natural Earth 10m Rivers & Lake Centerlines** | Major river centerlines for projected nearest-river distance (`km`) and map overlay | Natural Earth (`nvkelso/natural-earth-vector`, `ne_10m_rivers_lake_centerlines.geojson`) | Public Domain (CC0) | 1:10 million vector lines | WGS 84 (`EPSG:4326`); projected to `EPSG:7755` for metric distances | Current |
| **GeoNames India (`IN.zip`)** | Real Indian village and town coordinates, feature codes, and DEM elevation (`4,288` sampled settlements across `716` districts) | GeoNames (`download.geonames.org/export/dump/IN.zip`) | CC BY 4.0 | Point settlement coordinates | WGS 84 (`EPSG:4326`) | Current |
| **Open-Meteo Weather & GloFAS Flood API** | Real-time precipitation, 7-day rain forecast, and river discharge (`m³/s`) on map click | Open-Meteo (`api.open-meteo.com`, `flood-api.open-meteo.com`) | CC BY 4.0 (Non-commercial / Open API) | ~9 km weather / ~0.05° GloFAS hydrology grid | WGS 84 (`EPSG:4326`) | Real-time & 7-day forecast |

## Reproducible Download Instructions

All raw datasets and environmental rasters are downloaded and extracted programmatically via:

```bash
python -m src.run_pipeline --refresh-env
```

Or to reuse the cached environmental extractions in `data/processed/` and re-run preprocessing, GIS spatial joins, model training, SHAP, and GeoJSON exports offline:

```bash
python -m src.run_pipeline
```

## Non-Flood Observation Basis (Defensible Ground Truth)

- Rather than sampling unmonitored random points and assuming absence of a report equals absence of flooding, every district in `flood_dataset.csv` is evaluated using **satellite-observed flood inundation (`Corrected_Percent_Flooded_Area`)** from `District_FloodedArea.csv` (which removes permanent water bodies).
- Districts with `Corrected_Percent_Flooded_Area >= 1.0%` are labeled `1` (Observed Significant Flood Inundation), and districts observed by the same satellite archive with `< 1.0%` inundated area are labeled `0` (Observed Low/Non-Inundated).
- In **INDOFLOODS**, the 59 `Restricted` CWC gauges (whose flood records are withheld under transboundary policy rather than observed to be zero) are explicitly excluded from negative labeling and documented.
