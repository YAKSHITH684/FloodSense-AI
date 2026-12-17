"""Tests for village-level GIS layer and real-time flood risk utilities."""

from __future__ import annotations

import pandas as pd
import pytest

from src.config import PROCESSED_DIR
from src.gis_analysis import load_administrative_boundaries
from src.realtime_map import compute_dynamic_realtime_risk, lookup_clicked_area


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
    if not v_path.exists() or not p_path.exists():
        pytest.skip("Processed village or predictions layer missing.")

    villages = pd.read_csv(v_path)
    preds = pd.read_csv(p_path)
    assert len(villages) >= 3000
    assert {"name", "district_name", "state_name", "latitude", "longitude", "susceptibility_score", "risk_category"}.issubset(villages.columns)
    assert villages["susceptibility_score"].between(0.0, 1.0).all()

    dists, _ = load_administrative_boundaries()
    sample = preds.iloc[0]
    res = lookup_clicked_area(float(sample["latitude"]), float(sample["longitude"]), preds, dists, villages)
    assert res["district_row"] is not None
    assert res["village_row"] is not None
