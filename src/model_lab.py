"""Modular Six-Model Evaluation Laboratory for FloodSense AI.

Supports custom CSV uploads, strict leakage-free train/test preprocessing,
fair evaluation across 6 classifiers + compatible pre-trained FloodSense models,
timing benchmarks, ROC/confusion/feature-importance extraction, and
generalization-aware best-model recommendation.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import FEATURE_COLUMNS, MODELS_DIR

LAB_MODELS = [
    "Random Forest",
    "Decision Tree",
    "XGBoost",
    "Support Vector Machine (SVM)",
    "Logistic Regression",
    "K-Nearest Neighbors (KNN)",
]

PRETRAINED_MAP = {
    "Pre-trained: Logistic Regression": "logistic_regression",
    "Pre-trained: Decision Tree": "decision_tree",
    "Pre-trained: Random Forest": "random_forest",
    "Pre-trained: XGBoost": "xgboost",
    "Pre-trained: SVM": "svm",
    "Pre-trained: KNN": "knn",
}


@dataclass
class ValidationReport:
    is_valid: bool
    errors: list[str]
    warnings: list[str]
    n_rows_raw: int
    n_rows_clean: int
    n_classes: int
    class_counts: dict[str, int]
    missing_summary: dict[str, int]
    numeric_features: list[str]
    categorical_features: list[str]
    dropped_high_cardinality: list[str]


def validate_uploaded_dataframe(
    df: pd.DataFrame,
    target_col: str,
    selected_features: list[str],
    max_cat_cardinality: int = 40,
) -> ValidationReport:
    """Validate uploaded CSV dataset, target column, missing values, and feature types."""
    errors: list[str] = []
    warnings: list[str] = []

    if df is None or df.empty:
        return ValidationReport(
            is_valid=False,
            errors=["Uploaded CSV is empty."],
            warnings=[],
            n_rows_raw=0,
            n_rows_clean=0,
            n_classes=0,
            class_counts={},
            missing_summary={},
            numeric_features=[],
            categorical_features=[],
            dropped_high_cardinality=[],
        )

    n_rows_raw = len(df)
    if target_col not in df.columns:
        errors.append(f"Target column '{target_col}' not found in dataset.")
        return ValidationReport(False, errors, warnings, n_rows_raw, 0, 0, {}, {}, [], [], [])

    clean = df.dropna(subset=[target_col]).copy()
    n_dropped_target = n_rows_raw - len(clean)
    if n_dropped_target > 0:
        warnings.append(f"Dropped {n_dropped_target} row(s) with missing target values in '{target_col}'.")

    if len(clean) < 20:
        errors.append(f"At least 20 valid rows are required after dropping missing targets (found {len(clean)}).")

    vc = clean[target_col].astype(str).value_counts()
    n_classes = len(vc)
    if n_classes < 2:
        errors.append(f"Target column '{target_col}' must have at least 2 distinct classes (found {n_classes}).")
    elif (vc < 2).any():
        rare = vc[vc < 2].index.tolist()
        errors.append(f"Every target class needs at least 2 samples; too few in: {rare}.")
    if n_classes > 15:
        errors.append(f"Target column '{target_col}' has {n_classes} classes; please choose a classification target.")

    usable_feats = [c for c in selected_features if c in clean.columns and c != target_col]
    if not usable_feats:
        errors.append("Select at least 1 valid feature column.")

    numeric_features: list[str] = []
    categorical_features: list[str] = []
    dropped_high_cardinality: list[str] = []

    for col in usable_feats:
        if clean[col].isna().all():
            warnings.append(f"Dropped all-missing column '{col}'.")
            continue
        if pd.api.types.is_numeric_dtype(clean[col]) and not pd.api.types.is_bool_dtype(clean[col]):
            numeric_features.append(col)
        else:
            nunique = int(clean[col].nunique(dropna=True))
            if nunique > max_cat_cardinality:
                dropped_high_cardinality.append(col)
                warnings.append(
                    f"Excluded high-cardinality text/ID column '{col}' ({nunique} unique values) to prevent overfitting/memory issues."
                )
            elif nunique <= 1:
                warnings.append(f"Excluded constant column '{col}'.")
            else:
                categorical_features.append(col)

    if not numeric_features and not categorical_features:
        errors.append("No usable numeric or low-cardinality categorical features remain after validation.")

    missing_summary = {
        c: int(clean[c].isna().sum()) for c in (numeric_features + categorical_features) if clean[c].isna().sum() > 0
    }
    if missing_summary:
        warnings.append(
            f"Missing values detected in {len(missing_summary)} feature(s); will be imputed strictly inside the training pipeline."
        )

    return ValidationReport(
        is_valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        n_rows_raw=n_rows_raw,
        n_rows_clean=len(clean),
        n_classes=n_classes,
        class_counts={str(k): int(v) for k, v in vc.to_dict().items()},
        missing_summary=missing_summary,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        dropped_high_cardinality=dropped_high_cardinality,
    )


def build_lab_preprocessor(numeric_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
    """Create leakage-free preprocessor fit only on training data."""
    transformers = []
    if numeric_features:
        transformers.append(
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                numeric_features,
            )
        )
    if categorical_features:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_features,
            )
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def _instantiate_classifier(model_name: str, n_classes: int, y_train: np.ndarray, random_state: int) -> Any:
    """Instantiate one of the 6 supported classification models."""
    if model_name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=250,
            max_depth=12,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        )
    if model_name == "Decision Tree":
        return DecisionTreeClassifier(
            max_depth=8,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=random_state,
        )
    if model_name == "XGBoost":
        if n_classes == 2:
            neg = int((y_train == 0).sum())
            pos = int((y_train == 1).sum())
            spw = neg / max(pos, 1)
            return XGBClassifier(
                n_estimators=250,
                max_depth=4,
                learning_rate=0.06,
                subsample=0.85,
                colsample_bytree=0.85,
                scale_pos_weight=spw,
                eval_metric="logloss",
                random_state=random_state,
                n_jobs=4,
            )
        return XGBClassifier(
            n_estimators=250,
            max_depth=4,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="mlogloss",
            random_state=random_state,
            n_jobs=4,
        )
    if model_name == "Support Vector Machine (SVM)":
        base_svc = SVC(kernel="rbf", C=1.0, class_weight="balanced", random_state=random_state)
        return CalibratedClassifierCV(base_svc, cv=3, ensemble=False)
    if model_name == "Logistic Regression":
        return LogisticRegression(max_iter=2000, class_weight="balanced", random_state=random_state)
    if model_name == "K-Nearest Neighbors (KNN)":
        n_neighbors = min(7, max(3, int(np.sqrt(len(y_train))) // 2 * 2 + 1))
        return KNeighborsClassifier(n_neighbors=min(7, max(1, len(y_train) - 1)))
    raise ValueError(f"Unsupported model: {model_name}")


def check_pretrained_compatibility(df_cols: list[str], class_labels: list[str]) -> bool:
    """Check if dataset matches pre-trained FloodSense feature schema and binary {0, 1} target."""
    has_features = set(FEATURE_COLUMNS).issubset(set(df_cols))
    normalized_classes = {str(c).strip() for c in class_labels}
    return has_features and normalized_classes.issubset({"0", "1", "0.0", "1.0"})


def _extract_feature_importance(pipe: Pipeline, X_test: pd.DataFrame, y_test: np.ndarray, random_state: int) -> list[dict[str, float]]:
    """Extract native feature importance (trees/linear) or permutation importance fallback."""
    prep = pipe.named_steps["preprocessor"]
    clf = pipe.named_steps["classifier"]
    raw_names = [
        n.replace("num__", "").replace("cat__", "") for n in prep.get_feature_names_out().tolist()
    ]

    if hasattr(clf, "feature_importances_"):
        vals = np.asarray(clf.feature_importances_, dtype=float)
        pairs = sorted(zip(raw_names, vals), key=lambda x: x[1], reverse=True)
        return [{"feature": f, "importance": round(float(v), 5)} for f, v in pairs[:15]]

    if hasattr(clf, "coef_"):
        coefs = np.mean(np.abs(clf.coef_), axis=0) if clf.coef_.ndim > 1 else np.abs(clf.coef_[0])
        pairs = sorted(zip(raw_names, coefs), key=lambda x: x[1], reverse=True)
        return [{"feature": f, "importance": round(float(v), 5)} for f, v in pairs[:15]]

    # Permutation importance on raw X_test for SVM / KNN (zero leakage)
    try:
        perm = permutation_importance(pipe, X_test, y_test, n_repeats=5, random_state=random_state, scoring="f1_weighted")
        pairs = sorted(zip(X_test.columns.tolist(), perm.importances_mean), key=lambda x: x[1], reverse=True)
        return [{"feature": f, "importance": round(float(max(0.0, v)), 5)} for f, v in pairs[:15]]
    except Exception:
        return []


def run_six_model_comparison(
    df: pd.DataFrame,
    target_col: str,
    selected_features: list[str],
    selected_models: list[str],
    test_size: float = 0.25,
    stratify: bool = True,
    group_col: str | None = None,
    include_pretrained: bool = False,
    random_state: int = 42,
) -> dict[str, Any]:
    """Validate dataset, create an identical train/test split, train/evaluate selected models, and recommend best model."""
    if len(selected_models) < 2:
        raise ValueError("Please select at least 2 models to compare.")

    report = validate_uploaded_dataframe(df, target_col, selected_features)
    if not report.is_valid:
        raise ValueError("Dataset validation failed: " + " | ".join(report.errors))

    clean = df.dropna(subset=[target_col]).copy().reset_index(drop=True)
    feat_cols = report.numeric_features + report.categorical_features

    # Ensure categorical features are string typed cleanly before splitting
    X_all = clean[feat_cols].copy()
    for c in report.categorical_features:
        X_all[c] = X_all[c].astype(str)

    le = LabelEncoder()
    y_raw = clean[target_col].astype(str).str.replace(r"\.0$", "", regex=True)
    y_all = le.fit_transform(y_raw)
    class_names = le.classes_.tolist()
    n_classes = len(class_names)

    # Identical split across all models (supports spatial group split to prevent leakage)
    if group_col and group_col in clean.columns and clean[group_col].nunique() >= 3:
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_idx, test_idx = next(gss.split(X_all, y_all, groups=clean[group_col].astype(str)))
        split_method = f"GroupShuffleSplit (grouped by '{group_col}')"
    else:
        indices = np.arange(len(clean))
        strat_target = y_all if stratify else None
        train_idx, test_idx = train_test_split(
            indices, test_size=test_size, stratify=strat_target, random_state=random_state
        )
        split_method = "Stratified Train/Test Split" if stratify else "Random Train/Test Split"

    X_train, X_test = X_all.iloc[train_idx].copy(), X_all.iloc[test_idx].copy()
    y_train, y_test = y_all[train_idx], y_all[test_idx]

    avg_mode = "binary" if n_classes == 2 else "weighted"
    results_list: list[dict[str, Any]] = []
    roc_curves: dict[str, dict[str, Any]] = {}
    confusion_matrices: dict[str, list[list[int]]] = {}
    feature_importances: dict[str, list[dict[str, float]]] = {}
    pred_table = pd.DataFrame({"actual_target": le.inverse_transform(y_test)})

    # 1. Train & evaluate selected models on identical split
    for model_name in selected_models:
        prep = build_lab_preprocessor(report.numeric_features, report.categorical_features)
        clf = _instantiate_classifier(model_name, n_classes=n_classes, y_train=y_train, random_state=random_state)
        pipe = Pipeline([("preprocessor", prep), ("classifier", clf)])

        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        train_time_s = time.perf_counter() - t0

        train_pred = pipe.predict(X_train)
        train_acc = float(accuracy_score(y_train, train_pred))

        t1 = time.perf_counter()
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test) if hasattr(pipe, "predict_proba") else None
        pred_time_ms = (time.perf_counter() - t1) * 1000.0

        roc_auc_val: float | None = None
        if y_prob is not None and len(np.unique(y_test)) >= 2:
            try:
                if n_classes == 2:
                    roc_auc_val = float(roc_auc_score(y_test, y_prob[:, 1]))
                    fpr, tpr, _ = roc_curve(y_test, y_prob[:, 1])
                    roc_curves[model_name] = {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "auc": round(roc_auc_val, 4)}
                else:
                    roc_auc_val = float(roc_auc_score(y_test, y_prob, multi_class="ovr", average="weighted"))
            except Exception:
                roc_auc_val = None

        test_acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, average=avg_mode, zero_division=0))
        rec = float(recall_score(y_test, y_pred, average=avg_mode, zero_division=0))
        f1 = float(f1_score(y_test, y_pred, average=avg_mode, zero_division=0))
        cm = confusion_matrix(y_test, y_pred, labels=list(range(n_classes))).tolist()

        confusion_matrices[model_name] = cm
        feature_importances[model_name] = _extract_feature_importance(pipe, X_test, y_test, random_state)

        safe_key = model_name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("-", "_")
        pred_table[f"pred_{safe_key}"] = le.inverse_transform(y_pred)
        if y_prob is not None and n_classes == 2:
            pred_table[f"prob_{safe_key}"] = np.round(y_prob[:, 1], 4)

        results_list.append(
            {
                "Model": model_name,
                "Source": "Trained on Split",
                "Train Accuracy": round(train_acc, 4),
                "Test Accuracy": round(test_acc, 4),
                "Generalization Gap": round(train_acc - test_acc, 4),
                "Precision": round(prec, 4),
                "Recall": round(rec, 4),
                "F1-Score": round(f1, 4),
                "ROC-AUC": round(roc_auc_val, 4) if roc_auc_val is not None else None,
                "Train Time (s)": round(train_time_s, 4),
                "Pred Time (ms)": round(pred_time_ms, 3),
            }
        )

    # 2. Optionally evaluate compatible pre-trained FloodSense artifacts (read-only)
    pretrained_compatible = check_pretrained_compatibility(clean.columns.tolist(), class_names)
    if include_pretrained and pretrained_compatible:
        X_test_pre = clean.iloc[test_idx][FEATURE_COLUMNS].copy()
        for disp_name, fname in PRETRAINED_MAP.items():
            m_path = MODELS_DIR / f"{fname}.joblib"
            if not m_path.exists():
                continue
            pre_pipe = joblib.load(m_path)
            t1 = time.perf_counter()
            y_pred_pre = pre_pipe.predict(X_test_pre)
            y_prob_pre = pre_pipe.predict_proba(X_test_pre)[:, 1]
            pred_time_ms = (time.perf_counter() - t1) * 1000.0

            test_acc = float(accuracy_score(y_test, y_pred_pre))
            prec = float(precision_score(y_test, y_pred_pre, average="binary", zero_division=0))
            rec = float(recall_score(y_test, y_pred_pre, average="binary", zero_division=0))
            f1 = float(f1_score(y_test, y_pred_pre, average="binary", zero_division=0))
            auc_val = float(roc_auc_score(y_test, y_prob_pre)) if len(np.unique(y_test)) == 2 else None
            if auc_val is not None:
                fpr, tpr, _ = roc_curve(y_test, y_prob_pre)
                roc_curves[disp_name] = {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "auc": round(auc_val, 4)}
            confusion_matrices[disp_name] = confusion_matrix(y_test, y_pred_pre, labels=[0, 1]).tolist()
            pred_table[f"pred_pretrained_{fname}"] = y_pred_pre
            pred_table[f"prob_pretrained_{fname}"] = np.round(y_prob_pre, 4)

            results_list.append(
                {
                    "Model": disp_name,
                    "Source": "Pre-trained Artifact",
                    "Train Accuracy": None,
                    "Test Accuracy": round(test_acc, 4),
                    "Generalization Gap": None,
                    "Precision": round(prec, 4),
                    "Recall": round(rec, 4),
                    "F1-Score": round(f1, 4),
                    "ROC-AUC": round(auc_val, 4) if auc_val is not None else None,
                    "Train Time (s)": 0.0,
                    "Pred Time (ms)": round(pred_time_ms, 3),
                }
            )

    summary_df = pd.DataFrame(results_list)

    # Best model recommendation based on live-trained held-out test metrics + generalization penalty
    # (Excludes pre-trained artifacts so in-sample training overlap cannot distort the recommendation,
    # and NEVER selects by training accuracy alone.)
    live_df = summary_df[summary_df["Source"] == "Trained on Split"].reset_index(drop=True)

    def _rank_key(row: pd.Series) -> tuple:
        gap = row["Generalization Gap"]
        overfit_penalty = 0.05 if (pd.notna(gap) and gap > 0.12) else 0.0
        auc = row["ROC-AUC"] if pd.notna(row["ROC-AUC"]) else row["Test Accuracy"]
        return (
            round(float(row["F1-Score"]) - overfit_penalty, 4),
            float(auc),
            float(row["Recall"]),
            -(float(gap) if pd.notna(gap) else 0.0),
        )

    best_idx = max(range(len(live_df)), key=lambda i: _rank_key(live_df.iloc[i]))
    best_row = live_df.iloc[best_idx].to_dict()

    overfit_models = [
        r["Model"]
        for r in results_list
        if r["Generalization Gap"] is not None and r["Generalization Gap"] > 0.12
    ]

    recommendation = {
        "best_model": best_row["Model"],
        "test_f1": best_row["F1-Score"],
        "test_roc_auc": best_row["ROC-AUC"],
        "test_recall": best_row["Recall"],
        "test_accuracy": best_row["Test Accuracy"],
        "train_accuracy": best_row["Train Accuracy"],
        "generalization_gap": best_row["Generalization Gap"],
        "overfit_warnings": overfit_models,
        "rationale": (
            f"Recommended **{best_row['Model']}** based on held-out test F1-Score ({best_row['F1-Score']:.4f}), "
            f"Recall ({best_row['Recall']:.4f}), and generalization stability—not training accuracy alone."
        ),
    }

    return {
        "validation": report,
        "split_method": split_method,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "class_names": class_names,
        "pretrained_compatible": pretrained_compatible,
        "summary_df": summary_df,
        "roc_curves": roc_curves,
        "confusion_matrices": confusion_matrices,
        "feature_importances": feature_importances,
        "predictions_df": pred_table,
        "recommendation": recommendation,
    }
