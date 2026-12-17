# FloodSense AI – Technical Specification

**Project:** Machine Learning-Based Flood Susceptibility Mapping & GIS Intelligence Platform  
**Project Type:** Individual Assessment  
**Duration:** 72 Hours  
**Version:** 1.0  
**Status:** Development Specification

---

## 1. Project Overview

FloodSense AI is an educational machine learning and Geographic Information System (GIS) application designed to estimate flood susceptibility using historical flood observations and environmental parameters.

The system analyzes geographical and environmental features, generates flood susceptibility probabilities using trained machine learning models, categorizes locations into risk levels, and visualizes the results through an interactive GIS dashboard.

### Primary Objectives

- Analyze historical flood observations.
- Identify environmental factors associated with flood occurrences.
- Train and compare multiple classification algorithms.
- Generate location-specific flood susceptibility scores.
- Perform GIS-based spatial analysis.
- Visualize flood susceptibility through an interactive dashboard.
- Demonstrate responsible usage of AI development tools.

## 2. Project Scope

### In Scope

- Historical flood dataset collection.
- Environmental dataset integration.
- Data cleaning and preprocessing.
- Exploratory Data Analysis (EDA).
- Machine learning model training.
- Model performance evaluation.
- Flood susceptibility estimation.
- GIS spatial operations.
- Interactive geographical visualization.
- Streamlit dashboard development.
- Technical documentation.

### Out of Scope

- Operational flood warning systems.
- Scientifically validated real-time flood forecasting.
- Emergency response automation.
- Guaranteed prediction of future flood events.

## 3. Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python 3.11+ |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Advanced ML | XGBoost (optional) |
| GIS Processing | GeoPandas, Shapely |
| Geographical Visualization | Folium |
| Dashboard | Streamlit |
| Data Visualization | Matplotlib, Plotly |
| Development Environment | VS Code, Jupyter Notebook |
| Version Control | Git, GitHub |
| AI Assistance | ChatGPT, Gemini, GitHub Copilot |

## 4. Data Requirements

### 4.1 Historical Flood Data

The system requires documented historical flood observations.

Required information:

- Observation location.
- Latitude and longitude.
- Flood occurrence label.
- Historical event date, where available.
- Original data source.

Target variable:

| Label | Description |
|---|---|
| 0 | Observed non-flooded location |
| 1 | Observed flooded location |

Non-flood observations must have a defensible observation basis. Absence of a recorded flood must not automatically be treated as proof that flooding never occurred.

### 4.2 Environmental Features

| Feature | Data Type | Description |
|---|---|---|
| Latitude | Float | Geographic latitude |
| Longitude | Float | Geographic longitude |
| Elevation | Float | Terrain elevation in metres |
| Slope | Float | Terrain slope in degrees |
| Rainfall | Float | Rainfall in documented units |
| River Distance | Float | Distance from nearest river |
| Land Cover | Category | Land-use and land-cover class |
| Flood Label | Integer | Binary target variable |

### 4.3 Recommended Dataset Sources

- ISRO NRSC Bhuvan – Flood hazard and inundation information.
- India Flood Inventory – Historical flood observations.
- NASA POWER – Historical meteorological data.
- Copernicus DEM – Elevation data.
- Relevant administrative boundary datasets – District and state boundaries.

All datasets must include source attribution, licensing information, spatial resolution, coordinate reference system and temporal coverage.

## 5. System Architecture

The application follows this processing architecture:

1. Historical Flood Data Collection
2. Environmental Data Collection
3. Data Integration
4. Data Preprocessing
5. Exploratory Data Analysis
6. Feature Engineering
7. Machine Learning Training
8. Model Evaluation
9. Flood Susceptibility Estimation
10. GIS Spatial Analysis
11. Interactive Dashboard Visualization

## 6. Functional Requirements

| ID | Module | Functional Requirement |
|---|---|---|
| FR-01 | Data Collection | Import historical flood observations |
| FR-02 | Data Collection | Integrate environmental datasets |
| FR-03 | Preprocessing | Handle missing values |
| FR-04 | Preprocessing | Remove duplicate and invalid records |
| FR-05 | EDA | Generate statistical summaries |
| FR-06 | EDA | Analyze environmental relationships |
| FR-07 | ML | Train Logistic Regression |
| FR-08 | ML | Train Random Forest |
| FR-09 | Evaluation | Calculate precision, recall and F1-score |
| FR-10 | Evaluation | Generate confusion matrices |
| FR-11 | Prediction | Generate susceptibility probabilities |
| FR-12 | Risk Analysis | Classify locations into three risk levels |
| FR-13 | GIS | Process geographical coordinates |
| FR-14 | GIS | Load administrative boundaries |
| FR-15 | GIS | Perform spatial join |
| FR-16 | Mapping | Display interactive risk maps |
| FR-17 | Dashboard | Display risk distribution |
| FR-18 | Dashboard | Display model comparison |
| FR-19 | Dashboard | Filter locations by risk category |
| FR-20 | Dashboard | Display location-specific information |

## 7. Machine Learning Specifications

### 7.1 Algorithms

**Model 1: Logistic Regression**

Purpose:
- Establish a baseline classification model.
- Understand relationships between input features and flood observations.

**Model 2: Random Forest Classifier**

Purpose:
- Model nonlinear relationships.
- Analyze multiple environmental features.
- Extract feature importance.

**Optional Model 3: XGBoost**

Purpose:
- Explore gradient boosting classification.
- Compare performance against the baseline models.

### 7.2 Training Requirements

- Separate training and testing datasets.
- Use geographical blocks or event-based grouping for validation.
- Prevent geographical data leakage.
- Apply appropriate preprocessing.
- Handle class imbalance where necessary.
- Save trained models for subsequent predictions.

### 7.3 Evaluation Metrics

The following metrics must be generated:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- Confusion Matrix.

Recall and F1-score should receive particular attention because flood classification may involve imbalanced observations.

### 7.4 Prediction Output

The trained model must generate a probability representing the estimated likelihood of the positive flood class.

```python
probability = model.predict_proba(features)[:, 1]
```

### 7.5 Risk Classification

Initial illustrative thresholds:

| Probability | Risk Level | Color |
|---|---|---|
| Below 0.33 | Low | Green |
| 0.33–0.65 | Moderate | Orange |
| 0.66–1.00 | High | Red |

Thresholds must be documented and evaluated. Model probabilities must not automatically be interpreted as calibrated real-world flood probabilities.

## 8. GIS Specifications

### 8.1 Geospatial Processing

- Use GeoPandas for geospatial data handling.
- Use Shapely for geometric operations.
- Use WGS84 (EPSG:4326) for geographic coordinates.
- Use suitable projected coordinate systems for distance and area calculations.

### 8.2 Mandatory Spatial Operation

Implement a spatial join between prediction points and administrative boundary polygons.

Expected output:

- Prediction point coordinates.
- Associated administrative region.
- Predicted susceptibility score.
- Risk category.

### 8.3 Map Requirements

The interactive map must support:

- Zooming and panning.
- Administrative boundary visualization.
- Risk-based marker colors.
- Location selection.
- Environmental parameter display.
- Susceptibility score display.
- Risk category filtering.

## 9. Dashboard Specifications

The Streamlit application must contain the following sections.

### 9.1 Overview

Display:
- Total analyzed locations.
- Low-risk location count.
- Moderate-risk location count.
- High-risk location count.
- Overall risk distribution.

### 9.2 GIS Risk Map

Display:
- Interactive geographical map.
- Administrative boundaries.
- Risk-colored locations.
- Location-specific prediction information.

### 9.3 ML Model Comparison

Display:
- Logistic Regression results.
- Random Forest results.
- Precision comparison.
- Recall comparison.
- F1-score comparison.
- Confusion matrices.

### 9.4 Environmental Analysis

Display:
- Rainfall distribution.
- Elevation distribution.
- Slope distribution.
- River distance analysis.
- Land-cover distribution.
- Environmental feature relationships.

### 9.5 Prediction Explorer

Allow users to:
- Select an available location.
- View environmental parameters.
- View predicted susceptibility score.
- View the corresponding risk category.

### 9.6 About and Limitations

Explain:
- Dataset sources.
- Methodology.
- Model limitations.
- Spatial limitations.
- AI tools used.

## 10. Non-Functional Requirements

- The application must execute using documented setup instructions.
- The system must produce reproducible model results.
- The application must not fabricate observations or metrics.
- Source datasets must be documented.
- Model training and prediction must be modular.
- Missing data must be handled appropriately.
- The dashboard must display actual model outputs.
- The application must clearly communicate its educational purpose.

## 11. Acceptance Criteria

The project is considered complete when:

- [ ] Historical flood observations are collected from documented sources.
- [ ] Environmental datasets are integrated.
- [ ] Data preprocessing is implemented.
- [ ] EDA is completed.
- [ ] At least two ML models are trained.
- [ ] Both models are evaluated on held-out geographical locations or events.
- [ ] Susceptibility scores are generated using actual model predictions.
- [ ] Three risk categories are implemented.
- [ ] Actual geographical coordinates are used.
- [ ] Administrative boundaries are displayed.
- [ ] At least one GIS spatial operation is implemented.
- [ ] Interactive Folium map is functional.
- [ ] Streamlit dashboard is functional.
- [ ] Model comparison is displayed.
- [ ] README and AI usage documentation are completed.
- [ ] Loom demonstration is recorded.

## 12. Optional Enhancements

After completing all mandatory requirements:

1. SHAP-based explainable AI.
2. Feature importance visualization.
3. Downloadable CSV prediction reports.
4. District-level susceptibility comparison.
5. Live rainfall information.
6. Advanced geographical risk analysis.
7. Model probability calibration and uncertainty analysis.

## 13. AI Tools Usage Documentation

AI tools may be used for:

- Understanding machine learning concepts.
- Exploring dataset sources.
- Debugging Python code.
- Understanding GIS operations.
- Improving dashboard design.
- Preparing documentation.

All AI-generated code and suggestions must be independently reviewed and tested.

The project must document:
- AI tool name.
- Purpose of usage.
- Generated assistance.
- Validation performed.
- Corrections made.

## 14. Known Project Limitations

1. Historical flood inventories may contain incomplete or geographically biased observations.
2. Environmental datasets may have different spatial resolutions and collection dates.
3. Model performance may vary across geographical regions.
4. Susceptibility estimation does not indicate the timing or severity of an actual future flood.
5. Predictions may be affected by missing environmental variables and data quality.

## 15. Submission Requirements

The final submission must include:

- Complete GitHub repository.
- Dataset sources and download instructions.
- EDA notebook.
- ML training and evaluation results.
- GIS spatial analysis implementation.
- Functional Streamlit dashboard.
- README.md.
- SPEC.md.
- AI_USAGE.md.
- 5–7 minute Loom video.

## 16. Assessment Alignment

| Evaluation Parameter | Marks |
|---|---:|
| Machine Learning Implementation | 25 |
| GIS Integration and Spatial Analysis | 25 |
| Data Preprocessing and EDA | 15 |
| Communication and Explanation | 15 |
| AI Tools Usage and Understanding | 10 |
| Dashboard and Code Quality | 10 |
| **Total** | **100** |

---

**Final Project Goal**

Deliver a reproducible, data-driven and interactive flood susceptibility estimation system that demonstrates practical machine learning, geospatial analysis, data processing and dashboard development within the 72-hour assessment period.

**Project Name:** FloodSense AI  
**Main Application:** Streamlit  
**Primary Goal:** Demonstrate technical competence and qualify for the final interview.