# FloodSense AI — ML-Based Flood Susceptibility Mapping & GIS Intelligence Platform

**FloodSense AI** is an educational Machine Learning and Geographic Information System (GIS) platform that estimates spatial flood susceptibility across Indian districts and villages by integrating historical flood inventories with multi-source terrain, hydrological, meteorological, and land-cover datasets.

> **Educational Disclaimer:** FloodSense AI is designed strictly for educational and analytical exploration. Susceptibility scores represent relative spatial likelihoods derived from historical flood observations—not real-time flood forecasts, inundation depth predictions, or operational early-warning alerts.

---

## 1. Problem Statement & Objectives

### Problem Statement
Flooding in India varies sharply across river basins, elevation gradients, monsoon regimes, and land-cover types. Relying solely on scattered event reports introduces reporting bias and spatial data leakage if models are evaluated with naive random splits. **FloodSense AI** addresses this by combining satellite-observed flood inundation ground truth with multi-source environmental features, metric GIS spatial analysis, and state-grouped spatial validation.

### Objectives
- Integrate documented historical flood inventories with open-access elevation, slope, rainfall, river network, and land-cover datasets.
- Implement reproducible data cleaning, coordinate validation, missing-value handling, and exploratory data analysis (EDA).
- Train and compare six classification algorithms under strict **state-grouped spatial validation** (`StratifiedGroupKFold`) to distinguish training vs. held-out test generalization.
- Generate dynamic 0–1 flood susceptibility probabilities and non-overlapping risk levels (`Low: < 0.33`, `Moderate: 0.33 to < 0.66`, `High: ≥ 0.66`).
- Perform GeoPandas/Shapely spatial analysis (`EPSG:4326` & `EPSG:7755`), including point-in-polygon spatial joins and interactive Folium mapping.
- Deliver an interactive 8-section Streamlit dashboard, including a **Six-Model Evaluation Laboratory** for custom CSV uploads and PDF/CSV reporting.

---

## 2. System Architecture

1. **Data Collection (`src/data_collection.py`):** Programmatically fetches IFI v3/IFI-Impacts, INDOFLOODS, geoBoundaries ADM1/ADM2, Natural Earth rivers, NASA POWER precipitation (`PRECTOTCORR`), Copernicus DEM GLO-30, and ESA WorldCover 10m COGs.
2. **Preprocessing & Integration (`src/preprocessing.py`):** Disambiguates Indian district names, validates geographic bounds (`EPSG:4326`), deduplicates records, computes projected nearest-river distances (`EPSG:7755`), audits missing values and IQR outliers, and generates both `flood_dataset.csv` (`717` districts) and `indofloods_events_dataset.csv` (`4,548` CWC events).
3. **Exploratory Data Analysis (`notebooks/01_eda_and_preprocessing.ipynb`):** Audits schema, dtypes, missingness, duplicates, IQR outliers, target class balance, environmental distributions, correlations, and geographic patterns.
4. **GIS Spatial Analysis (`src/gis_analysis.py`, `src/realtime_map.py`):** Performs point-in-polygon spatial joins (`gpd.sjoin`) between prediction points and ADM2 boundaries, computes projected polygon areas (`EPSG:7755`), scores `4,288` GeoNames villages, and queries live Open-Meteo/GloFAS conditions on map click.
5. **ML Training & Spatial Evaluation (`src/train_models.py`, `src/predict.py`):** Trains 6 scikit-learn/XGBoost pipelines with `StratifiedGroupKFold` grouped by `state_name`, computes Train vs. Held-Out Test metrics, calibration curves, SHAP explanations, and external validation against `155` Open INDOFLOODS CWC gauges.
6. **Interactive Dashboard & Model Lab (`app.py`, `src/model_lab.py`, `src/report_export.py`):** Provides an 8-section Light Geo-Hazard & Hydro-Intelligence Streamlit interface with dataset-aware GIS factor selection, custom CSV evaluation, and PDF/CSV report export.

---

## 3. Technologies Used

| Layer | Technologies |
|---|---|
| Language & Core | Python 3.12, Pandas, NumPy, PyArrow |
| Machine Learning & XAI | Scikit-learn (`LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`, `CalibratedClassifierCV(SVC)`, `KNeighborsClassifier`), XGBoost, SHAP, Joblib |
| GIS & Remote Sensing | GeoPandas, Shapely, PyProj, Rasterio, Folium, `streamlit-folium` |
| Visualization & UI | Streamlit, Plotly, Matplotlib, Seaborn |
| Notebooks & Testing | Jupyter (`nbformat`, `nbconvert`), Pytest |

---

## 4. Dataset Sources, Preprocessing & EDA Methodology

See [data/DATASET_SOURCES.md](data/DATASET_SOURCES.md) for full source attributions, licenses, spatial resolutions, CRSs, and temporal coverage:
- **Historical Floods:** India Flood Inventory v3 & IFI-Impacts (`Zenodo 10.5281/zenodo.4742142`) and INDOFLOODS (`Zenodo 10.5281/zenodo.14584654`).
- **Environmental Drivers:** Copernicus DEM GLO-30 (elevation & 3×3 Horn slope), NASA POWER (`PRECTOTCORR` annual & monsoon rainfall), ESA WorldCover 10m v200 (land cover), Natural Earth 10m Rivers, GeoNames India (`IN.zip`), and Open-Meteo Weather & GloFAS Flood APIs.

### Preprocessing & Defensible Ground Truth
- **Non-Flood Observation Basis:** Districts are labeled using satellite-observed flood inundation (`Corrected_Percent_Flooded_Area >= 1.0%` after removing permanent water) so every `0` and `1` label is empirically observed. In INDOFLOODS, `59` `Restricted` CWC gauges with withheld records are explicitly excluded rather than treated as non-flooded.
- **Pipeline Hygiene:** Coordinate bounds (`6°–38°N, 68°–98°E`), deduplication (`shapeID`, lat/lon), median/mode imputation (`SimpleImputer`), `StandardScaler` for linear/distance models (`LogisticRegression`, `SVM`, `KNN`), and `OneHotEncoder(handle_unknown="ignore")` for `land_cover` are encapsulated inside Scikit-learn `Pipeline` objects fit strictly on training folds.

### EDA Methodology ([notebooks/01_eda_and_preprocessing.ipynb](notebooks/01_eda_and_preprocessing.ipynb))
Inspects dataset dimensions and dtypes, missing values, duplicates, IQR outliers (retaining real Himalayan/monsoon extremes), flood vs. non-flood class balance, histograms + KDEs for elevation/rainfall/slope/river distance, land-cover flood rates, Pearson correlation heatmap, and national choropleth + gauge point maps.

---

## 5. Machine Learning Algorithms & Evaluation Results

All 6 models are evaluated on **717 matched Indian districts** (`391` Flooded, `326` Low/Non-Inundated) using **5-fold `StratifiedGroupKFold` grouped by State/UT** and a held-out unseen-state test block (`9` states, `n = 153` test / `564` train):

| Model | Holdout Train Acc | Holdout Test Acc | 5-Fold Spatial CV Acc | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression** | 0.7004 | 0.8235 | 0.6974 | 0.7219 | 0.7238 | 0.7229 | 0.7533 |
| **Decision Tree** | 0.8848 | 0.7712 | 0.7183 | 0.7455 | 0.7340 | 0.7397 | 0.7528 |
| **Random Forest** | 0.9220 | 0.8235 | 0.7336 | 0.7762 | 0.7187 | 0.7463 | 0.8118 |
| **XGBoost (Primary)** | 0.9805 | 0.8170 | **0.7392** | **0.7656** | **0.7519** | **0.7587** | **0.8118** |
| **SVM (Calibrated RBF)** | 0.8050 | 0.7451 | 0.7197 | 0.7375 | 0.7545 | 0.7459 | 0.8032 |
| **KNN (`k=7`)** | 0.8121 | 0.6405 | 0.6946 | 0.7324 | 0.6931 | 0.7122 | 0.7535 |

- **Primary Model Justification:** **XGBoost** is selected not on training accuracy (`0.9805`), but because it achieves the highest **5-fold Spatial CV F1-Score (`0.7587`)**, strong **Recall (`0.7519`)**, and tied-highest **ROC-AUC (`0.8118`)** across unseen states.
- **Environmental-Only Ablation (RF without Lat/Lon):** Spatial CV Accuracy `0.7071`, F1 `0.7273`, ROC-AUC `0.7828`.
- **Non-Overlapping Risk Thresholds (`0.00`–`1.00`):**
  - **Low (`< 0.33`):** Green (`267` districts, `23.97%` observed flood rate)
  - **Moderate (`0.33 to < 0.66`):** Orange (`132` districts, `53.79%` observed flood rate)
  - **High (`≥ 0.66`):** Red (`318` districts, `80.50%` observed flood rate)
- **External Hydrological Validation (`155` Open INDOFLOODS CWC Gauges):** `60.0%` classified as Moderate/High risk (mean score `0.5143`).

---

## 6. GIS Implementation & Spatial Join Explanation

- **Coordinate Reference Systems:** Geographic coordinates are stored and rendered in **WGS 84 (`EPSG:4326`)**, while metric calculations—nearest-river distance (`compute_river_distance`) and polygon area (`compute_district_areas_km2`)—are projected into **WGS 84 / India NSF LCC (`EPSG:7755`)**.
- **Spatial Join (`perform_spatial_join` in `src/gis_analysis.py`):** Converts prediction points into a `GeoDataFrame` and performs `gpd.sjoin(..., predicate="within")` against India ADM2 district polygons (`735` districts) and ADM1 state polygons (`36` states/UTs), with a projected `gpd.sjoin_nearest` fallback for coastal boundary points. Outputs `flood_predictions.geojson` and `district_susceptibility.geojson`.
- **Village Layer & Live Click Lookup (`src/realtime_map.py`):** Scores `4,288` GeoNames Indian villages across `716` districts and resolves map clicks (`lookup_clicked_area`) to the enclosing district, nearest village, and live Open-Meteo precipitation + GloFAS river discharge.

---

## 7. Dashboard Features & Visuals (8 Sections in `app.py`)

![FloodSense AI Hero Banner](assets/hero_banner.png)

1. **1. Overview:** Total analyzed locations, Low/Moderate/High risk KPI cards, overall distribution pie chart, top 15 states bar chart, and CSV prediction export.
2. **2. GIS Risk Map:** Interactive Folium map with a 9-option dataset-aware environmental/hydrological factor selector (risk, elevation, slope, rainfall, river proximity, land cover, drainage density, stream order, sinuosity), OSM / Esri Terrain Topo / Esri Satellite basemaps, ADM2 zones, ADM1 borders, Natural Earth rivers, 155 INDOFLOODS drainage catchments, 4,288 GeoNames villages, 155 CWC gauges, click-to-inspect popups, and live Open-Meteo/GloFAS weather lookup.
3. **3. ML Model Comparison:** Train vs. Held-Out Test comparison table and bar chart, grouped metric comparison, 6 confusion matrices, SHAP global importance, reliability calibration curves, threshold verification, and external/ablation checks.
4. **4. Environmental Analysis:** Rainfall & elevation histograms by flood label, slope & river distance boxplots by risk category, land-cover breakdown, and correlation heatmap.
5. **5. Prediction Explorer:** Location selector showing exact 7 input features fed to the model, live `predict_proba` across all 6 saved models vs. Spatial CV OOF scores, local SHAP bar chart, live 30-day NASA POWER rainfall query, and an interactive What-If Simulator.
6. **6. About & Limitations:** Documented sources, methodology, spatial leakage prevention, limitations, and AI usage summary.
7. **7. Six-Model Lab:** 9-step workspace to upload custom CSVs (or load **717 Districts** / **4,548 INDOFLOODS Events**), preview schema/missingness, choose target/features/spatial block column, configure identical train/test splits, train 2–6 models, optionally benchmark pre-trained FloodSense models, and download CSV/PDF reports.
8. **8. Data Processing & EDA:** Preprocessing audit KPIs, missingness before/after table, target balance chart, `describe()` summary, IQR outlier inspection, and downloadable preprocessed CSV.

![FloodSense AI GIS-to-ML Architecture](assets/gis_pipeline_art.png)

---

## 8. Project Folder Structure

```text
TerraFlood AI/
├── app.py                          # 8-section Streamlit dashboard & Six-Model Lab
├── pyproject.toml                  # Pytest configuration
├── requirements.txt                # Python dependencies
├── Spec.md                         # Technical specification
├── README.md                       # Complete documentation
├── AI_USAGE.md                     # Responsible AI usage & validation log
├── .streamlit/config.toml          # Light Geo-Hazard & Hydro-Intelligence theme
├── assets/                         # Custom hero banner, radar emblem & GIS-to-ML illustrations
├── data/
│   ├── DATASET_SOURCES.md          # Dataset provenance, licenses, resolution, CRS
│   ├── raw/                        # IFI v3, INDOFLOODS, GeoNames, geoBoundaries, Natural Earth
│   └── processed/                  # flood_dataset.csv, indofloods_events_dataset.csv, villages, GeoJSONs, SHAP
├── models/                         # 6 saved .joblib pipelines, metrics.json, threshold_evaluation.csv
├── notebooks/
│   └── 01_eda_and_preprocessing.ipynb  # Executed EDA & preprocessing audit notebook
├── src/
│   ├── config.py                   # Paths, CRS, thresholds, feature definitions, district aliases
│   ├── data_collection.py          # Zenodo/GitHub/NASA POWER/Copernicus DEM/WorldCover extractors
│   ├── preprocessing.py            # Cleaning, matching, river distance, district & event datasets
│   ├── gis_analysis.py             # GeoPandas/Shapely spatial joins & EPSG:7755 projections
│   ├── predict.py                  # Modular prediction & dynamic risk classification
│   ├── train_models.py             # State-grouped spatial CV, 6-model training, SHAP, calibration
│   ├── realtime_map.py             # GeoNames village layer + Open-Meteo/GloFAS live conditions
│   ├── model_lab.py                # Custom CSV validation, fair splitting & 6-model comparison engine
│   ├── report_export.py            # Multi-page PDF evaluation report generator
│   └── run_pipeline.py             # End-to-end CLI pipeline runner
└── tests/
    ├── test_pipeline.py            # Data integrity, spatial join, and 6-model pipeline tests
    ├── test_model_lab.py           # Validation, split fairness, artifact preservation & PDF tests
    └── test_realtime_map.py        # Dynamic risk scoring & click lookup tests
```

---

## 9. How to Run Locally

```powershell
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Re-run preprocessing, GIS spatial joins, 6-model training, SHAP & village layer
python -m src.run_pipeline
# Pass --refresh-env to re-download raw datasets and satellite rasters from scratch

# 3. Launch the Streamlit dashboard
streamlit run app.py

# 4. Run automated tests
pytest -v

# 5. Open the executed EDA notebook
jupyter lab notebooks/01_eda_and_preprocessing.ipynb
```

---

## 10. Known Project Limitations, Future Improvements & AI Tools Documentation

### Limitations
1. **Non-Operational Educational Scope:** Susceptibility scores reflect long-term spatial patterns from historical archives and do not predict exact flood dates, warning lead times, or inundation depths.
2. **District Representative-Point Sampling:** Point terrain and land-cover features at each district's interior representative point cannot capture all intra-district micro-topography across large or mountainous districts.
3. **Multi-Resolution & Inventory Bias:** Inputs span 10 m land cover, 30 m DEM, ~50 km NASA POWER rainfall, and historical inventories (`1967–2023`) that may under-report pre-satellite rural floods.
4. **Probability Calibration:** Raw classifier probabilities (especially margin/tree-based models) must be evaluated via the Reliability Diagram before any physical probability interpretation.

### Future Improvements
1. Sub-district raster grid inference (30 m DEM + 10 m WorldCover tile scoring) for continuous inundation heatmaps.
2. Integration of Topographic Wetness Index (TWI), soil moisture, and full-India HydroSHEDS flow accumulation rasters (complementing the INDOFLOODS 155-basin drainage catchment layer now on the GIS map).
3. Post-hoc isotonic/Platt probability calibration pipelines across all 6 spatial-CV models.

### AI Tools Used & Validation
AI development assistants (Antigravity / Gemini and ChatGPT conceptual reference) were used for dataset endpoint discovery, modular refactoring, GIS/Streamlit debugging, and documentation review. Every generated dataset alignment, spatial join, training pipeline, notebook execution, and metric was independently executed and verified via `python -m src.run_pipeline`, `nbconvert --execute`, `pytest -v`, and `streamlit.testing.v1.AppTest` (see [AI_USAGE.md](AI_USAGE.md)).
