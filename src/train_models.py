"""Machine learning training, spatial validation, SHAP explainability, and calibration for FloodSense AI."""

from __future__ import annotations

import json
import logging
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    MODELS_DIR,
    NUMERIC_FEATURES,
    PROCESSED_DIR,
    RANDOM_STATE,
    TARGET_COL,
)
from src.gis_analysis import (
    build_district_choropleth_geojson,
    load_administrative_boundaries,
    perform_spatial_join,
)
from src.predict import classify_risk_series, risk_color

logger = logging.getLogger(__name__)


def build_preprocessor(numeric_cols: list[str], categorical_cols: list[str], scale_numeric: bool = True) -> ColumnTransformer:
    """Create column transformer for numeric and categorical environmental features."""
    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), numeric_cols),
            ("cat", Pipeline(cat_steps), categorical_cols),
        ],
        remainder="drop",
    )


def build_model_pipelines(scale_pos_weight: float) -> dict[str, Pipeline]:
    """Instantiate the six FloodSense AI classification pipelines."""
    return {
        "logistic_regression": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES, scale_numeric=True)),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=2000,
                        C=1.0,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "decision_tree": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES, scale_numeric=False)),
                (
                    "classifier",
                    DecisionTreeClassifier(
                        max_depth=8,
                        min_samples_leaf=4,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES, scale_numeric=False)),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=400,
                        max_depth=10,
                        min_samples_leaf=3,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "xgboost": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES, scale_numeric=False)),
                (
                    "classifier",
                    XGBClassifier(
                        n_estimators=300,
                        max_depth=4,
                        learning_rate=0.05,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        scale_pos_weight=scale_pos_weight,
                        eval_metric="logloss",
                        random_state=RANDOM_STATE,
                        n_jobs=4,
                    ),
                ),
            ]
        ),
        "svm": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES, scale_numeric=True)),
                (
                    "classifier",
                    CalibratedClassifierCV(
                        SVC(kernel="rbf", C=1.0, class_weight="balanced", random_state=RANDOM_STATE),
                        cv=3,
                        ensemble=False,
                    ),
                ),
            ]
        ),
        "knn": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES, scale_numeric=True)),
                ("classifier", KNeighborsClassifier(n_neighbors=7)),
            ]
        ),
    }


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    """Compute classification, confusion matrix, and calibration metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "confusion_matrix": cm.tolist(),
        "n_samples": int(len(y_true)),
        "positive_rate": round(float(np.mean(y_true)), 4),
    }


def _aggregate_ohe_feature_names(raw_names: list[str]) -> list[str]:
    """Map transformed preprocessor feature names to clean human-readable labels."""
    clean = []
    for name in raw_names:
        if name.startswith("num__"):
            clean.append(name.replace("num__", ""))
        elif name.startswith("cat__land_cover_"):
            clean.append("land_cover: " + name.replace("cat__land_cover_", ""))
        else:
            clean.append(name)
    return clean


def train_and_evaluate(dataset_path: str | None = None) -> dict[str, Any]:
    """Train Logistic Regression, Random Forest, and XGBoost with state-grouped spatial validation."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(dataset_path or (PROCESSED_DIR / "flood_dataset.csv"))
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COL].to_numpy().astype(int)
    groups = df["state_name"].to_numpy()

    neg_count = int((y == 0).sum())
    pos_count = int((y == 1).sum())
    scale_pos_weight = neg_count / max(pos_count, 1)

    # 5-fold StratifiedGroupKFold grouped by state_name to prevent geographical data leakage
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    splits = list(sgkf.split(X, y, groups))
    holdout_train_idx, holdout_test_idx = splits[0]
    holdout_states = sorted(df.iloc[holdout_test_idx]["state_name"].unique().tolist())

    pipelines = build_model_pipelines(scale_pos_weight=scale_pos_weight)

    results: dict[str, Any] = {
        "validation_strategy": "5-fold StratifiedGroupKFold grouped by State/UT (zero state-level leakage)",
        "holdout_test_states": holdout_states,
        "holdout_train_size": int(len(holdout_train_idx)),
        "holdout_test_size": int(len(holdout_test_idx)),
        "models": {},
    }

    oof_probs: dict[str, np.ndarray] = {name: np.zeros(len(df), dtype=float) for name in pipelines}

    for model_name in pipelines:
        # 1. Held-out geographical block (unseen states) evaluation
        holdout_pipe = build_model_pipelines(scale_pos_weight=scale_pos_weight)[model_name]
        holdout_pipe.fit(X.iloc[holdout_train_idx], y[holdout_train_idx])
        holdout_train_prob = holdout_pipe.predict_proba(X.iloc[holdout_train_idx])[:, 1]
        holdout_train_metrics = compute_metrics(y[holdout_train_idx], holdout_train_prob)
        holdout_prob = holdout_pipe.predict_proba(X.iloc[holdout_test_idx])[:, 1]
        holdout_metrics = compute_metrics(y[holdout_test_idx], holdout_prob)

        # 2. Full 5-fold state-grouped cross-validation (out-of-fold predictions for all districts)
        fold_metrics = []
        for fold_id, (tr_idx, val_idx) in enumerate(splits):
            fold_pipe = build_model_pipelines(scale_pos_weight=scale_pos_weight)[model_name]
            fold_pipe.fit(X.iloc[tr_idx], y[tr_idx])
            val_prob = fold_pipe.predict_proba(X.iloc[val_idx])[:, 1]
            oof_probs[model_name][val_idx] = val_prob
            fold_metrics.append(compute_metrics(y[val_idx], val_prob))

        oof_overall = compute_metrics(y, oof_probs[model_name])

        # Calibration curve (8 quantile/uniform bins)
        frac_pos, mean_pred = calibration_curve(y, oof_probs[model_name], n_bins=8, strategy="quantile")

        # 3. Fit final production pipeline on full dataset for explorer & external validation
        final_pipe = build_model_pipelines(scale_pos_weight=scale_pos_weight)[model_name]
        final_pipe.fit(X, y)
        joblib.dump(final_pipe, MODELS_DIR / f"{model_name}.joblib")

        # Extract feature importance / coefficients (permutation fallback for SVM / KNN)
        prep = final_pipe.named_steps["preprocessor"]
        clf = final_pipe.named_steps["classifier"]
        feat_names = _aggregate_ohe_feature_names(prep.get_feature_names_out().tolist())
        if hasattr(clf, "feature_importances_"):
            imp_vals = clf.feature_importances_
            feat_imp = [
                {"feature": fname, "importance": round(float(val), 5)}
                for fname, val in sorted(zip(feat_names, imp_vals), key=lambda x: x[1], reverse=True)
            ]
        elif hasattr(clf, "coef_"):
            imp_vals = np.abs(clf.coef_[0])
            feat_imp = [
                {"feature": fname, "importance": round(float(val), 5)}
                for fname, val in sorted(zip(feat_names, imp_vals), key=lambda x: x[1], reverse=True)
            ]
        else:
            perm = permutation_importance(final_pipe, X, y, n_repeats=5, random_state=RANDOM_STATE, scoring="f1")
            feat_imp = [
                {"feature": fname, "importance": round(float(max(0.0, val)), 5)}
                for fname, val in sorted(zip(FEATURE_COLUMNS, perm.importances_mean), key=lambda x: x[1], reverse=True)
            ]

        results["models"][model_name] = {
            "holdout_train": holdout_train_metrics,
            "holdout_test": holdout_metrics,
            "spatial_cv_oof": oof_overall,
            "spatial_cv_fold_means": {
                k: round(float(np.mean([fm[k] for fm in fold_metrics])), 4)
                for k in ["accuracy", "precision", "recall", "f1_score", "roc_auc", "brier_score"]
            },
            "calibration": {
                "mean_predicted_prob": [round(float(v), 4) for v in mean_pred],
                "fraction_of_positives": [round(float(v), 4) for v in frac_pos],
            },
            "feature_importance": feat_imp,
        }

    # Ablation check: environmental-only Random Forest (without latitude/longitude)
    env_only_cols = [c for c in FEATURE_COLUMNS if c not in ("latitude", "longitude")]
    env_num_cols = [c for c in NUMERIC_FEATURES if c not in ("latitude", "longitude")]
    env_oof = np.zeros(len(df), dtype=float)
    for tr_idx, val_idx in splits:
        env_pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(env_num_cols, CATEGORICAL_FEATURES, scale_numeric=False)),
                ("classifier", RandomForestClassifier(n_estimators=400, max_depth=10, min_samples_leaf=3, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1)),
            ]
        )
        env_pipe.fit(X[env_only_cols].iloc[tr_idx], y[tr_idx])
        env_oof[val_idx] = env_pipe.predict_proba(X[env_only_cols].iloc[val_idx])[:, 1]
    results["ablation_env_only_rf_oof"] = compute_metrics(y, env_oof)

    # Select best model by Spatial CV OOF F1-score (tie-break ROC-AUC)
    best_model_name = max(
        results["models"].keys(),
        key=lambda m: (results["models"][m]["spatial_cv_oof"]["f1_score"], results["models"][m]["spatial_cv_oof"]["roc_auc"]),
    )
    results["primary_model"] = best_model_name

    # SHAP global & local explanation on primary tree model (fallback to random_forest if LR won)
    shap_model_name = best_model_name if best_model_name in ("random_forest", "xgboost") else "random_forest"
    shap_pipe = joblib.load(MODELS_DIR / f"{shap_model_name}.joblib")
    prep = shap_pipe.named_steps["preprocessor"]
    clf = shap_pipe.named_steps["classifier"]
    X_trans = prep.transform(X)
    feat_names = _aggregate_ohe_feature_names(prep.get_feature_names_out().tolist())
    explainer = shap.TreeExplainer(clf)
    shap_vals = explainer.shap_values(X_trans)
    if isinstance(shap_vals, list):
        shap_pos = np.asarray(shap_vals[1])
    elif getattr(shap_vals, "ndim", 2) == 3:
        shap_pos = shap_vals[:, :, 1]
    else:
        shap_pos = np.asarray(shap_vals)

    mean_abs_shap = np.mean(np.abs(shap_pos), axis=0)
    shap_global = [
        {"feature": f, "mean_abs_shap": round(float(v), 5)}
        for f, v in sorted(zip(feat_names, mean_abs_shap), key=lambda x: x[1], reverse=True)
    ]
    results["shap_model"] = shap_model_name
    results["shap_global_importance"] = shap_global

    shap_df = pd.DataFrame(np.round(shap_pos, 5), columns=feat_names)
    shap_df.insert(0, "shapeID", df["shapeID"].values)
    shap_df.to_csv(PROCESSED_DIR / "shap_values.csv", index=False)

    # Generate out-of-fold susceptibility predictions across all districts (zero spatial leakage)
    pred_df = df.copy()
    for m_name, probs in oof_probs.items():
        pred_df[f"prob_{m_name}"] = np.round(probs, 4)
    pred_df["susceptibility_score"] = pred_df[f"prob_{best_model_name}"]
    pred_df["risk_category"] = classify_risk_series(pred_df["susceptibility_score"])
    pred_df["risk_color"] = [risk_color(r) for r in pred_df["risk_category"]]

    # Threshold evaluation table (Section 7.5)
    thresh_rows = []
    for cat in ["Low", "Moderate", "High"]:
        sub = pred_df[pred_df["risk_category"] == cat]
        thresh_rows.append(
            {
                "risk_category": cat,
                "count": int(len(sub)),
                "share_pct": round(100.0 * len(sub) / len(pred_df), 2),
                "mean_predicted_score": round(float(sub["susceptibility_score"].mean()), 4) if len(sub) else 0.0,
                "observed_flood_rate": round(float(sub["flood_label"].mean()), 4) if len(sub) else 0.0,
                "median_flooded_area_pct": round(float(sub["corrected_percent_flooded_area"].median()), 3) if len(sub) else 0.0,
            }
        )
    pd.DataFrame(thresh_rows).to_csv(MODELS_DIR / "threshold_evaluation.csv", index=False)
    results["threshold_evaluation"] = thresh_rows

    # External validation against 155 Open INDOFLOODS CWC river gauge stations
    indo_path = PROCESSED_DIR / "indofloods_validation.csv"
    if indo_path.exists():
        indo_df = pd.read_csv(indo_path)
        best_pipe = joblib.load(MODELS_DIR / f"{best_model_name}.joblib")
        indo_probs = best_pipe.predict_proba(indo_df[FEATURE_COLUMNS])[:, 1]
        indo_df["susceptibility_score"] = np.round(indo_probs, 4)
        indo_df["risk_category"] = classify_risk_series(indo_probs)
        indo_df["risk_color"] = [risk_color(r) for r in indo_df["risk_category"]]
        indo_df.to_csv(PROCESSED_DIR / "indofloods_validation.csv", index=False)
        results["indofloods_external_validation"] = {
            "n_cwc_gauges": int(len(indo_df)),
            "mean_susceptibility_score": round(float(indo_probs.mean()), 4),
            "pct_moderate_or_high": round(float(100.0 * np.mean(indo_probs >= 0.33)), 2),
            "pct_high": round(float(100.0 * np.mean(indo_probs >= 0.66)), 2),
            "risk_counts": {k: int(v) for k, v in indo_df["risk_category"].value_counts().to_dict().items()},
        }

    # Perform mandatory GIS spatial join & export GeoJSONs
    districts_gdf, states_gdf = load_administrative_boundaries()
    joined_points = perform_spatial_join(pred_df, districts=districts_gdf, states=states_gdf)
    joined_points.to_file(PROCESSED_DIR / "flood_predictions.geojson", driver="GeoJSON")
    joined_points.drop(columns="geometry").to_csv(PROCESSED_DIR / "flood_predictions.csv", index=False)

    choropleth = build_district_choropleth_geojson(pred_df, districts=districts_gdf)
    choropleth.to_file(PROCESSED_DIR / "district_susceptibility.geojson", driver="GeoJSON")

    (MODELS_DIR / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    res = train_and_evaluate()
    print("Primary model:", res["primary_model"])
    for m, info in res["models"].items():
        print(f"--- {m} ---")
        print("  Holdout (unseen states):", info["holdout_test"])
        print("  Spatial CV OOF:", info["spatial_cv_oof"])
    print("Ablation env-only RF OOF:", res["ablation_env_only_rf_oof"])
    print("Threshold evaluation:", res["threshold_evaluation"])
    print("INDOFLOODS external validation:", res.get("indofloods_external_validation"))
