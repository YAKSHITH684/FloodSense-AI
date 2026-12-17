"""Modular prediction and risk categorization utilities for FloodSense AI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import FEATURE_COLUMNS, MODELS_DIR, RISK_COLORS, RISK_LOW_MAX, RISK_MOD_MAX


def classify_risk_level(probability: float) -> str:
    """Classify susceptibility probability into Low (<0.33), Moderate (0.33-0.65), High (>=0.66)."""
    if probability < RISK_LOW_MAX:
        return "Low"
    if probability < RISK_MOD_MAX:
        return "Moderate"
    return "High"


def classify_risk_series(probabilities: np.ndarray | pd.Series) -> list[str]:
    """Vectorized risk categorization for an array of probabilities."""
    return [classify_risk_level(float(p)) for p in probabilities]


def risk_color(risk_level: str) -> str:
    """Return hex color for a risk level."""
    return RISK_COLORS.get(risk_level, "#607D8B")


def load_trained_model(model_name: str = "random_forest", models_dir: Path = MODELS_DIR) -> Any:
    """Load a persisted scikit-learn/XGBoost model pipeline."""
    model_path = models_dir / f"{model_name}.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Model artifact not found: {model_path}. Run training pipeline first.")
    return joblib.load(model_path)


def predict_susceptibility(df: pd.DataFrame, model_name: str = "random_forest", model: Any | None = None) -> pd.DataFrame:
    """Generate flood susceptibility probability and risk level for input feature rows."""
    if model is None:
        model = load_trained_model(model_name=model_name)

    features = df[FEATURE_COLUMNS].copy()
    probs = model.predict_proba(features)[:, 1]

    out = df.copy()
    out["susceptibility_score"] = np.round(probs.astype(float), 4)
    out["risk_category"] = classify_risk_series(probs)
    out["risk_color"] = [risk_color(r) for r in out["risk_category"]]
    return out
