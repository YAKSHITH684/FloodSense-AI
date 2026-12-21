# FloodSense AI – Responsible AI Tools Usage Documentation

This document records how AI development assistants were used during the **FloodSense AI** 72-hour assessment in accordance with **Section 13** of `Spec.md`. All AI-assisted code, dataset selections, geospatial operations, and model evaluations were independently executed, tested, and verified.

---

## 1. AI Tools Used & Summary Log

| AI Tool | Purpose of Usage | Generated Assistance | Validation Performed | Corrections & Engineering Decisions Made |
|---|---|---|---|---|
| **Antigravity / Gemini** | Dataset discovery, architecture design, Python/GIS implementation, Streamlit UI, Six-Model Lab, and documentation | Identified Zenodo/GitHub/GeoNames/Open-Meteo endpoints; scaffolded `src/` modules (`data_collection.py`, `preprocessing.py`, `gis_analysis.py`, `train_models.py`, `realtime_map.py`, `model_lab.py`, `report_export.py`), 8-section `app.py` (including dataset-aware GIS environmental factor selector and INDOFLOODS 155-basin drainage catchment layer), EDA notebook, and 16 automated tests. | Inspected raw schemas (`pandas`, `geopandas`), verified HTTP 200 responses and raster pixel values, executed `python -m src.run_pipeline`, executed Jupyter notebook cells end-to-end, and ran `pytest` (`16 passed`) + `AppTest` across sections, 6 models, and GIS factor layers. | **1) Prevented False-Negative Label Bug:** Excluded all 59 `Restricted` INDOFLOODS gauges and labeled districts using satellite-observed `Corrected_Percent_Flooded_Area`.<br>**2) Eliminated Sampling & Split Leakage:** Used uniform district sampling, `StratifiedGroupKFold` by State/UT, and identical test splits inside `model_lab.py` with pipelines fit strictly on training data.<br>**3) Generalization-Aware Model Selection:** Ranked models by held-out test F1/ROC-AUC with an overfitting gap penalty rather than training accuracy alone.<br>**4) Performance & GIS Fixes:** Lazily cached GeoJSON layers (`load_gis_layers`), replaced deprecated `SVC(probability=True)` with `CalibratedClassifierCV`, switched Folium basemaps to OpenStreetMap + Esri Topo, converted raw INDOFLOODS drainage density from `m/m²` to `km/km²`, and added dataset-aware GIS factor selection. |
| **ChatGPT / Gemini (Conceptual Reference)** | Clarifying geospatial CRS choices and spatial CV methodology | Compared geographic (`EPSG:4326`) vs India projected metric CRS (`EPSG:7755`) for distance/area operations and `StratifiedGroupKFold` vs random splitting. | Verified area and nearest-river distances in `EPSG:7755` against known Indian district sizes and river coordinates; checked environmental-only ablation without lat/lon. | Confirmed `EPSG:4326` is used for storage/Folium rendering while `EPSG:7755` (WGS 84 / India NSF LCC) is used strictly for `distance()` and `area` calculations. |

---

## 2. Verification Checklist

- [x] Every observation in `data/processed/flood_dataset.csv` traces directly to documented IMD, IFI-Impacts, Copernicus DEM, NASA POWER, ESA WorldCover, and Natural Earth sources.
- [x] No synthetic observations, fabricated metrics, or hardcoded dashboard outputs were used.
- [x] Spatial join (`gpd.sjoin`) and metric projections (`EPSG:7755`) were verified via `pytest`.
- [x] Held-out unseen-state evaluation and 5-fold state-grouped cross-validation metrics match `models/metrics.json` verbatim.
