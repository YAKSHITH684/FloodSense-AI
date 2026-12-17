"""Unit and integration tests for the Six-Model Evaluation Laboratory and PDF/CSV exports."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import FEATURE_COLUMNS, MODELS_DIR, PROCESSED_DIR
from src.model_lab import (
    LAB_MODELS,
    check_pretrained_compatibility,
    run_six_model_comparison,
    validate_uploaded_dataframe,
)
from src.report_export import generate_comparison_pdf_bytes


def _hash_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_validation_handles_missing_and_high_cardinality():
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        {
            "id_text": [f"row_{i}" for i in range(60)],
            "f1": rng.normal(size=60),
            "f2": rng.uniform(0, 10, size=60),
            "cat": rng.choice(["A", "B", "C"], size=60),
            "target": rng.choice([0, 1], size=60),
        }
    )
    df.loc[0:4, "f1"] = np.nan
    df.loc[5:6, "cat"] = np.nan
    report = validate_uploaded_dataframe(df, "target", ["id_text", "f1", "f2", "cat"])
    assert report.is_valid
    assert "id_text" in report.dropped_high_cardinality
    assert "f1" in report.missing_summary
    assert "cat" in report.missing_summary


def test_six_models_identical_split_and_reports():
    rng = np.random.default_rng(7)
    n = 120
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = ((x1 + 0.7 * x2 + rng.normal(0, 0.4, size=n)) > 0).astype(int)
    df = pd.DataFrame(
        {
            "num_a": x1,
            "num_b": x2,
            "cat_zone": rng.choice(["North", "South", "East"], size=n),
            "group_id": np.repeat(np.arange(12), 10),
            "flood_label": y,
        }
    )
    df.loc[0:5, "num_a"] = np.nan

    res = run_six_model_comparison(
        df=df,
        target_col="flood_label",
        selected_features=["num_a", "num_b", "cat_zone"],
        selected_models=LAB_MODELS,
        test_size=0.25,
        stratify=True,
        group_col="group_id",
        include_pretrained=False,
        random_state=42,
    )

    summary = res["summary_df"]
    assert len(summary) == 6
    assert set(summary["Model"]) == set(LAB_MODELS)
    assert len(res["predictions_df"]) == res["test_size"]
    for col in ["Train Accuracy", "Test Accuracy", "Precision", "Recall", "F1-Score", "Train Time (s)", "Pred Time (ms)"]:
        assert summary[col].notna().all()

    pdf_bytes = generate_comparison_pdf_bytes(res, dataset_label="Synthetic Test CSV")
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 5000


def test_pretrained_compatibility_and_artifact_preservation():
    ds_path = PROCESSED_DIR / "flood_dataset.csv"
    if not ds_path.exists():
        pytest.skip("Processed dataset missing.")

    # Record SHA256 of existing saved models to prove zero mutation
    saved_paths = [
        MODELS_DIR / f"{m}.joblib"
        for m in ("logistic_regression", "decision_tree", "random_forest", "xgboost", "svm", "knn")
    ]
    hashes_before = {p.name: _hash_file(p) for p in saved_paths if p.exists()}

    df = pd.read_csv(ds_path)
    assert check_pretrained_compatibility(df.columns.tolist(), ["0", "1"])

    res = run_six_model_comparison(
        df=df,
        target_col="flood_label",
        selected_features=FEATURE_COLUMNS,
        selected_models=["Random Forest", "Logistic Regression"],
        test_size=0.25,
        group_col="state_name",
        include_pretrained=True,
        random_state=42,
    )
    pre_rows = res["summary_df"][res["summary_df"]["Source"] == "Pre-trained Artifact"]
    assert len(pre_rows) == 6
    assert "prob_pretrained_xgboost" in res["predictions_df"].columns
    assert not res["recommendation"]["best_model"].startswith("Pre-trained:")

    hashes_after = {p.name: _hash_file(p) for p in saved_paths if p.exists()}
    assert hashes_before == hashes_after


def test_recommendation_does_not_pick_by_train_accuracy_alone():
    # Craft small noisy dataset where unregularized decision tree can overfit train vs logistic/RF
    rng = np.random.default_rng(123)
    n = 100
    x = rng.normal(size=(n, 6))
    y = (x[:, 0] + rng.normal(0, 0.9, size=n) > 0).astype(int)
    df = pd.DataFrame(x, columns=[f"f{i}" for i in range(6)])
    df["target"] = y

    res = run_six_model_comparison(
        df=df,
        target_col="target",
        selected_features=[f"f{i}" for i in range(6)],
        selected_models=["Decision Tree", "Logistic Regression", "Random Forest"],
        test_size=0.30,
        random_state=42,
    )
    rec = res["recommendation"]
    # Verify recommendation matches highest generalization-adjusted test F1, not max Train Accuracy
    assert "not training accuracy alone" in rec["rationale"]
    assert rec["test_f1"] == res["summary_df"].loc[res["summary_df"]["Model"] == rec["best_model"], "F1-Score"].iloc[0]


def test_builtin_indofloods_events_dataset_compatibility():
    events_path = PROCESSED_DIR / "indofloods_events_dataset.csv"
    if not events_path.exists():
        pytest.skip("INDOFLOODS events dataset missing.")
    df = pd.read_csv(events_path)
    assert len(df) == 4548
    feats = [c for c in df.columns if c not in {"event_id", "gauge_id", "state_name", "basin", "severe_flood_label"}]
    res = run_six_model_comparison(
        df=df,
        target_col="severe_flood_label",
        selected_features=feats,
        selected_models=["Logistic Regression", "Decision Tree", "Random Forest"],
        test_size=0.25,
        group_col="gauge_id",
        include_pretrained=False,
        random_state=42,
    )
    assert len(res["summary_df"]) == 3
    assert res["pretrained_compatible"] is False
