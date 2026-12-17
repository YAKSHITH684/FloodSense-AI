"""Unit and integration tests for FloodSense AI."""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest

from src.config import FEATURE_COLUMNS, MODELS_DIR, PROCESSED_DIR, RISK_COLORS
from src.gis_analysis import load_administrative_boundaries, perform_spatial_join
from src.predict import classify_risk_level, load_trained_model, predict_susceptibility


def test_risk_classification_thresholds():
    assert classify_risk_level(0.0) == "Low"
    assert classify_risk_level(0.329) == "Low"
    assert classify_risk_level(0.33) == "Moderate"
    assert classify_risk_level(0.659) == "Moderate"
    assert classify_risk_level(0.66) == "High"
    assert classify_risk_level(1.0) == "High"
    assert set(RISK_COLORS.keys()) == {"Low", "Moderate", "High"}


def test_processed_dataset_integrity():
    ds_path = PROCESSED_DIR / "flood_dataset.csv"
    if not ds_path.exists():
        pytest.skip("Processed dataset not generated yet.")
    df = pd.read_csv(ds_path)
    assert len(df) >= 650
    for col in FEATURE_COLUMNS + ["flood_label", "district_name", "state_name"]:
        assert col in df.columns
        assert df[col].isna().sum() == 0
    assert set(df["flood_label"].unique()).issubset({0, 1})
    assert df["latitude"].between(6.0, 38.0).all()
    assert df["longitude"].between(68.0, 98.0).all()
    assert (df["river_distance_km"] >= 0).all()


def test_spatial_join_outputs():
    ds_path = PROCESSED_DIR / "flood_dataset.csv"
    if not ds_path.exists():
        pytest.skip("Processed dataset not generated yet.")
    df = pd.read_csv(ds_path).head(10).copy()
    df["susceptibility_score"] = 0.5
    df["risk_category"] = "Moderate"
    districts, states = load_administrative_boundaries()
    joined = perform_spatial_join(df, districts=districts, states=states)
    assert str(joined.crs) == "EPSG:4326"
    assert joined["joined_district"].notna().all()
    assert (joined["district_area_km2"] > 0).all()


def test_models_and_metrics_exist_and_predict_valid_probabilities():
    metrics_path = MODELS_DIR / "metrics.json"
    ds_path = PROCESSED_DIR / "flood_dataset.csv"
    if not metrics_path.exists() or not ds_path.exists():
        pytest.skip("Models not trained yet.")

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    for model_name in ("logistic_regression", "decision_tree", "random_forest", "xgboost", "svm", "knn"):
        assert model_name in metrics["models"]
        assert "holdout_train" in metrics["models"][model_name]
        assert "holdout_test" in metrics["models"][model_name]
        assert "spatial_cv_oof" in metrics["models"][model_name]
        model = load_trained_model(model_name)
        sample = pd.read_csv(ds_path).head(5)
        preds = predict_susceptibility(sample, model_name=model_name, model=model)
        assert preds["susceptibility_score"].between(0.0, 1.0).all()
        assert set(preds["risk_category"]).issubset({"Low", "Moderate", "High"})
