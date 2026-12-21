"""FloodSense AI – Interactive ML & GIS Flood Susceptibility Dashboard.

Educational machine learning and GIS platform estimating flood susceptibility
across Indian districts using documented historical flood inventories and
environmental parameters (Copernicus DEM, NASA POWER, ESA WorldCover, Natural Earth).
"""

from __future__ import annotations

import json
from pathlib import Path

import folium
import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from folium.plugins import MarkerCluster
from streamlit_folium import st_folium

from src.config import (
    FEATURE_COLUMNS,
    GIS_RAW_DIR,
    MODELS_DIR,
    PROCESSED_DIR,
    RISK_COLORS,
    RISK_LOW_MAX,
    RISK_MOD_MAX,
)
from src.data_collection import fetch_recent_nasa_power_rainfall
from src.model_lab import (
    LAB_MODELS,
    check_pretrained_compatibility,
    run_six_model_comparison,
    validate_uploaded_dataframe,
)
from src.predict import classify_risk_level
from src.realtime_map import (
    LAND_COVER_COLORS,
    compute_dynamic_realtime_risk,
    fetch_live_flood_conditions,
    get_available_gis_factors,
    lookup_clicked_area,
)
from src.report_export import generate_comparison_pdf_bytes

st.set_page_config(
    page_title="FloodSense AI | Flood Susceptibility & GIS Platform",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_LABELS = {
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "svm": "SVM",
    "knn": "KNN",
}

MODEL_DESCRIPTIONS = {
    "logistic_regression": "Predicts classification outcomes using a logistic function.",
    "decision_tree": "Makes predictions using decision-based rules.",
    "random_forest": "Combines multiple decision trees.",
    "xgboost": "Uses gradient boosting to improve prediction performance.",
    "svm": "Finds an optimal decision boundary between classes.",
    "knn": "Classifies locations using nearest environmental neighbors.",
}

ASSETS_DIR = Path(__file__).resolve().parent / "assets"

UI_RISK_COLORS = {
    "Low": "#16A34A",
    "Moderate": "#EA580C",
    "High": "#DC2626",
}


def inject_custom_css() -> None:
    """Apply Light Geo-Hazard & Hydro-Intelligence CSS styling."""
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at 8% 8%, rgba(2, 132, 199, 0.08), transparent 38%),
                radial-gradient(circle at 92% 10%, rgba(234, 88, 12, 0.07), transparent 36%),
                linear-gradient(rgba(15, 23, 42, 0.025) 1px, transparent 1px),
                linear-gradient(90deg, rgba(15, 23, 42, 0.025) 1px, transparent 1px),
                #F8FAFC;
            background-size: auto, auto, 36px 36px, 36px 36px, auto;
            color: #0F172A;
        }
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #FFFFFF 0%, #F1F5F9 100%);
            border-right: 1px solid #CBD5E1;
        }
        .hero-banner {
            background: linear-gradient(125deg, #FFFFFF 0%, #F0F9FF 58%, #FFF7ED 100%);
            border: 1px solid #CBD5E1;
            border-left: 5px solid #0284C7;
            border-right: 5px solid #EA580C;
            border-radius: 16px;
            padding: 1.2rem 1.55rem;
            margin-bottom: 1.15rem;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.07);
        }
        .hazard-status-bar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.5rem;
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #C2410C;
            margin-bottom: 0.4rem;
        }
        .hazard-dot {
            display: inline-block;
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #16A34A;
            box-shadow: 0 0 6px rgba(22, 163, 74, 0.55);
            margin-right: 6px;
        }
        .hero-title {
            font-size: 1.82rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #0F172A;
            margin: 0 0 0.35rem 0;
        }
        .hero-subtitle {
            color: #334155;
            font-size: 0.94rem;
            margin: 0 0 0.85rem 0;
            line-height: 1.45;
        }
        .pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
        }
        .hero-pill {
            background: #E0F2FE;
            border: 1px solid #7DD3FC;
            color: #0369A1;
            border-radius: 8px;
            padding: 0.24rem 0.7rem;
            font-size: 0.77rem;
            font-weight: 600;
        }
        .hero-pill-alert {
            background: #FFEDD5;
            border: 1px solid #FDBA74;
            color: #C2410C;
            border-radius: 8px;
            padding: 0.24rem 0.7rem;
            font-size: 0.77rem;
            font-weight: 700;
        }
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 4px solid var(--accent, #0284C7);
            border-radius: 12px;
            padding: 0.95rem 1.15rem;
            box-shadow: 0 6px 18px rgba(15, 23, 42, 0.06);
            margin-bottom: 0.85rem;
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }
        .kpi-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 24px rgba(15, 23, 42, 0.1);
        }
        .kpi-label {
            color: #475569;
            font-size: 0.75rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.28rem;
        }
        .kpi-value {
            color: #0F172A;
            font-size: 1.9rem;
            font-weight: 800;
            font-variant-numeric: tabular-nums;
            line-height: 1.15;
        }
        .kpi-delta {
            color: var(--accent, #0284C7);
            font-size: 0.82rem;
            font-weight: 600;
            margin-top: 0.28rem;
        }
        .section-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #0284C7;
            border-radius: 12px;
            padding: 1rem 1.2rem;
            margin-bottom: 1rem;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
            color: #1E293B;
        }
        div[data-testid="stMetric"] {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.75rem 0.95rem;
            box-shadow: 0 3px 10px rgba(15, 23, 42, 0.04);
        }
        div[data-testid="stImage"] img {
            border-radius: 14px;
            border: 1px solid #E2E8F0;
            box-shadow: 0 6px 20px rgba(15, 23, 42, 0.07);
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.45rem;
        }
        .stTabs [data-baseweb="tab"] {
            background: #F1F5F9;
            border-radius: 8px 8px 0 0;
            padding: 0.5rem 1rem;
            border: 1px solid #CBD5E1;
            color: #334155;
        }
        .stTabs [aria-selected="true"] {
            border-bottom: 2px solid #0284C7 !important;
            color: #0284C7 !important;
            background: #FFFFFF !important;
            font-weight: 700;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, delta: str, accent: str, glow: str) -> str:
    """Return HTML for a light-theme hazard-telemetry KPI card."""
    return (
        f"<div class='kpi-card' style='--accent:{accent};--glow:{glow};'>"
        f"<div class='kpi-label'>{label}</div>"
        f"<div class='kpi-value'>{value}</div>"
        f"<div class='kpi-delta'>{delta}</div>"
        f"</div>"
    )


def style_plotly(fig: go.Figure) -> go.Figure:
    """Apply consistent Light Geo-Hazard styling to Plotly charts."""
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        font=dict(color="#0F172A", size=12),
        title_font=dict(size=15, color="#0F172A"),
        margin=dict(l=28, r=20, t=48, b=28),
        legend=dict(bgcolor="rgba(255,255,255,0.8)"),
    )
    fig.update_xaxes(gridcolor="#E2E8F0", zerolinecolor="#CBD5E1")
    fig.update_yaxes(gridcolor="#E2E8F0", zerolinecolor="#CBD5E1")
    return fig


@st.cache_data(show_spinner=False)
def load_dashboard_data() -> dict:
    """Load tabular predictions, SHAP values, village layer, and model metrics."""
    preds_path = PROCESSED_DIR / "flood_predictions.csv"
    metrics_path = MODELS_DIR / "metrics.json"
    indo_path = PROCESSED_DIR / "indofloods_validation.csv"
    villages_path = PROCESSED_DIR / "india_villages.csv"
    shap_path = PROCESSED_DIR / "shap_values.csv"
    audit_path = PROCESSED_DIR / "preprocessing_audit.json"

    if not preds_path.exists() or not metrics_path.exists():
        return {}

    preds = pd.read_csv(preds_path)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    indo_df = pd.read_csv(indo_path) if indo_path.exists() else None
    villages_df = pd.read_csv(villages_path) if villages_path.exists() else None
    shap_df = pd.read_csv(shap_path) if shap_path.exists() else None
    audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else {}

    return {
        "preds": preds,
        "metrics": metrics,
        "indo": indo_df,
        "villages": villages_df,
        "shap": shap_df,
        "audit": audit,
    }


@st.cache_data(show_spinner=False)
def load_gis_layers() -> dict:
    """Lazily load GeoJSON polygon, river, and catchment layers only when GIS Risk Map is viewed."""
    dist_geo_path = PROCESSED_DIR / "district_susceptibility.geojson"
    states_geo_path = GIS_RAW_DIR / "india_states.geojson"
    rivers_geo_path = PROCESSED_DIR / "india_rivers_clipped.geojson"
    catchments_geo_path = PROCESSED_DIR / "indofloods_catchments.geojson"

    def _read_simplified(path, tol: float):
        if not path.exists():
            return None
        gdf = gpd.read_file(path)
        gdf["geometry"] = gdf.geometry.simplify(tol, preserve_topology=True)
        return gdf

    return {
        "dist_geo": _read_simplified(dist_geo_path, 0.012),
        "states_geo": _read_simplified(states_geo_path, 0.015),
        "rivers_geo": _read_simplified(rivers_geo_path, 0.010),
        "catchments_geo": _read_simplified(catchments_geo_path, 0.012),
    }


@st.cache_resource(show_spinner=False)
def load_models() -> dict:
    models = {}
    for key in MODEL_LABELS:
        p = MODELS_DIR / f"{key}.joblib"
        if p.exists():
            models[key] = joblib.load(p)
    return models


def render_risk_badge(risk: str) -> str:
    color = UI_RISK_COLORS.get(risk, RISK_COLORS.get(risk, "#607D8B"))
    return (
        f"<span style='background:{color};color:white;padding:4px 12px;"
        f"border-radius:999px;font-weight:700;font-size:0.85rem;"
        f"box-shadow:0 0 12px {color}55;'>{risk} Risk</span>"
    )


def _interpolate_hex_color(value: float, vmin: float, vmax: float, palette: list[str]) -> str:
    """Linearly map a numeric value onto a multi-stop hex color ramp."""
    if not palette:
        return "#38BDF8"
    if vmax <= vmin:
        return palette[len(palette) // 2]
    t = float(np.clip((value - vmin) / (vmax - vmin), 0.0, 1.0))
    scaled = t * (len(palette) - 1)
    lo = int(np.floor(scaled))
    hi = min(lo + 1, len(palette) - 1)
    frac = scaled - lo
    c0 = tuple(int(palette[lo].lstrip("#")[i : i + 2], 16) for i in (0, 2, 4))
    c1 = tuple(int(palette[hi].lstrip("#")[i : i + 2], 16) for i in (0, 2, 4))
    rgb = tuple(int(round(c0[i] + (c1[i] - c0[i]) * frac)) for i in range(3))
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


def _render_gis_legend_html(factor_spec: dict, values_series: pd.Series | None) -> str:
    """Return compact HTML legend matching the active GIS environmental factor."""
    label = factor_spec["label"]
    desc = factor_spec.get("description", "")
    if factor_spec["kind"] == "categorical":
        if factor_spec["key"] == "risk_category":
            color_map = UI_RISK_COLORS
        else:
            present = sorted(values_series.dropna().unique().tolist()) if values_series is not None else []
            color_map = {k: LAND_COVER_COLORS.get(k, "#94A3B8") for k in present}
        swatches = "".join(
            f"<span style='display:inline-flex;align-items:center;gap:5px;margin-right:12px;font-size:0.8rem;color:#0F172A;'>"
            f"<span style='width:12px;height:12px;border-radius:3px;background:{col};display:inline-block;border:1px solid #33415533;'></span>"
            f"{name}</span>"
            for name, col in color_map.items()
        )
        return (
            f"<div style='background:#FFFFFF;border:1px solid #CBD5E1;border-radius:10px;padding:0.5rem 0.85rem;margin:0.35rem 0 0.65rem 0;'>"
            f"<div style='font-size:0.78rem;font-weight:700;color:#334155;margin-bottom:0.25rem;'>{label} — <span style='font-weight:400;'>{desc}</span></div>"
            f"<div style='display:flex;flex-wrap:wrap;gap:4px;'>{swatches}</div></div>"
        )

    palette = factor_spec.get("palette", ["#E0F2FE", "#0284C7", "#1E3A8A"])
    unit = factor_spec.get("unit", "")
    vmin = float(values_series.min()) if values_series is not None and not values_series.dropna().empty else 0.0
    vmax = float(values_series.max()) if values_series is not None and not values_series.dropna().empty else 1.0
    grad = ", ".join(palette)
    return (
        f"<div style='background:#FFFFFF;border:1px solid #CBD5E1;border-radius:10px;padding:0.5rem 0.85rem;margin:0.35rem 0 0.65rem 0;'>"
        f"<div style='font-size:0.78rem;font-weight:700;color:#334155;margin-bottom:0.25rem;'>{label} — <span style='font-weight:400;'>{desc}</span></div>"
        f"<div style='display:flex;align-items:center;gap:10px;'>"
        f"<span style='font-size:0.78rem;color:#0F172A;font-variant-numeric:tabular-nums;'>{vmin:,.2f} {unit}</span>"
        f"<div style='flex:1;height:12px;border-radius:6px;background:linear-gradient(90deg,{grad});border:1px solid #CBD5E1;'></div>"
        f"<span style='font-size:0.78rem;color:#0F172A;font-variant-numeric:tabular-nums;'>{vmax:,.2f} {unit}</span>"
        f"</div></div>"
    )


def build_folium_map(
    df_filtered: pd.DataFrame,
    dist_geo: gpd.GeoDataFrame | None,
    states_geo: gpd.GeoDataFrame | None,
    rivers_geo: gpd.GeoDataFrame | None,
    indo_df: pd.DataFrame | None,
    villages_df: pd.DataFrame | None,
    show_districts: bool,
    show_states: bool,
    show_rivers: bool,
    show_villages: bool,
    show_indofloods: bool,
    catchments_geo: gpd.GeoDataFrame | None = None,
    show_catchments: bool = False,
    factor_spec: dict | None = None,
) -> folium.Map:
    """Create interactive Folium GIS risk & environmental factor map with districts, villages, rivers, catchments, and gauges."""
    center_lat = float(df_filtered["latitude"].mean()) if len(df_filtered) else 22.5
    center_lon = float(df_filtered["longitude"].mean()) if len(df_filtered) else 79.0
    zoom_start = 7 if len(df_filtered) <= 45 and len(df_filtered) > 0 else 5

    active_source = factor_spec["source"] if factor_spec else "district"
    active_key = factor_spec["key"] if factor_spec else "risk_category"

    m = folium.Map(location=[center_lat, center_lon], zoom_start=zoom_start, tiles="OpenStreetMap", control_scale=True)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}",
        attr="Esri WorldTopoMap",
        name="Esri Terrain Topo",
        overlay=False,
        control=True,
    ).add_to(m)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri WorldImagery",
        name="Esri Satellite Imagery",
        overlay=False,
        control=True,
    ).add_to(m)

    if show_districts and dist_geo is not None:
        filtered_ids = set(df_filtered["shapeID"].tolist())
        sub_geo = dist_geo[dist_geo["shapeID"].isin(filtered_ids)].copy()
        if len(sub_geo) > 0:
            # Sync active model predictions into district polygons
            score_map = df_filtered.set_index("shapeID")["susceptibility_score"].to_dict()
            risk_map = df_filtered.set_index("shapeID")["risk_category"].to_dict()
            sub_geo["prob_display"] = sub_geo["shapeID"].map(score_map).fillna(sub_geo["predicted_probability"]).fillna(0).round(3)
            sub_geo["risk_display"] = sub_geo["shapeID"].map(risk_map).fillna(sub_geo["risk_category"]).fillna("Unanalyzed")

            # Compute per-polygon fill color for the selected district factor
            if active_source == "district" and factor_spec is not None and active_key != "risk_category":
                col = factor_spec["column"]
                if factor_spec["kind"] == "categorical":
                    sub_geo["fill_hex"] = sub_geo[col].fillna("No dominant class").map(lambda v: LAND_COVER_COLORS.get(str(v), "#94A3B8"))
                    sub_geo["factor_display"] = sub_geo[col].fillna("Unknown").astype(str)
                else:
                    vals = pd.to_numeric(sub_geo[col], errors="coerce")
                    vmin = float(vals.min()) if vals.notna().any() else 0.0
                    vmax = float(vals.max()) if vals.notna().any() else 1.0
                    pal = factor_spec.get("palette", ["#E0F2FE", "#0284C7", "#1E3A8A"])
                    sub_geo["fill_hex"] = [
                        _interpolate_hex_color(float(v), vmin, vmax, pal) if pd.notna(v) else "#CBD5E1"
                        for v in vals
                    ]
                    unit = factor_spec.get("unit", "")
                    sub_geo["factor_display"] = [f"{float(v):,.2f} {unit}".strip() if pd.notna(v) else "N/A" for v in vals]
                fill_opacity = 0.52
                layer_name = f"District Factor: {factor_spec['label']}"
                tooltip_fields = ["shapeName", "factor_display", "risk_display", "prob_display"]
                tooltip_aliases = ["District:", f"{factor_spec['label']}:", "Flood Risk:", "Susceptibility Score:"]
            elif active_source == "catchment":
                sub_geo["fill_hex"] = "#E2E8F0"
                sub_geo["factor_display"] = sub_geo["risk_display"]
                fill_opacity = 0.08
                layer_name = "District Boundaries (ADM2)"
                tooltip_fields = ["shapeName", "risk_display", "prob_display", "district_area_km2"]
                tooltip_aliases = ["District:", "Risk Level:", "Susceptibility Score:", "Area (km²):"]
            else:
                sub_geo["fill_hex"] = sub_geo["risk_display"].map(lambda r: UI_RISK_COLORS.get(r, "#90A4AE"))
                sub_geo["factor_display"] = sub_geo["risk_display"]
                fill_opacity = 0.30
                layer_name = "District Boundaries & Susceptibility"
                tooltip_fields = ["shapeName", "risk_display", "prob_display", "district_area_km2"]
                tooltip_aliases = ["District:", "Risk Level:", "Susceptibility Score:", "Area (km²):"]

            keep_geo_cols = list(dict.fromkeys(["shapeName", "prob_display", "risk_display", "district_area_km2", "factor_display", "fill_hex", "geometry"]))
            folium.GeoJson(
                sub_geo[keep_geo_cols].to_json(),
                name=layer_name,
                style_function=lambda feat, fo=fill_opacity: {
                    "fillColor": feat["properties"].get("fill_hex", "#90A4AE"),
                    "color": "#334155",
                    "weight": 0.65,
                    "fillOpacity": fo,
                },
                tooltip=folium.GeoJsonTooltip(
                    fields=tooltip_fields,
                    aliases=tooltip_aliases,
                    localize=True,
                ),
            ).add_to(m)

    if (show_catchments or active_source == "catchment") and catchments_geo is not None and len(catchments_geo) > 0:
        c_geo = catchments_geo.copy()
        if active_source == "catchment" and factor_spec is not None:
            c_col = factor_spec["column"]
            c_vals = pd.to_numeric(c_geo[c_col], errors="coerce")
            c_vmin = float(c_vals.min()) if c_vals.notna().any() else 0.0
            c_vmax = float(c_vals.max()) if c_vals.notna().any() else 1.0
            c_pal = factor_spec.get("palette", ["#ECFEFF", "#06B6D4", "#164E63"])
            c_geo["fill_hex"] = [
                _interpolate_hex_color(float(v), c_vmin, c_vmax, c_pal) if pd.notna(v) else "#CBD5E1"
                for v in c_vals
            ]
            c_fill_opacity = 0.48
            c_weight = 1.15
            c_dash = None
            c_layer_name = f"Drainage Catchments: {factor_spec['label']}"
        else:
            c_geo["fill_hex"] = "#0EA5E9"
            c_fill_opacity = 0.07
            c_weight = 1.25
            c_dash = "4, 4"
            c_layer_name = "Drainage Catchments (INDOFLOODS, 155)"

        c_geo["station_disp"] = c_geo["station"].fillna("Unknown")
        c_geo["basin_disp"] = c_geo["basin"].fillna("Unknown")
        c_geo["order_disp"] = c_geo["stream_order"].fillna(0).astype(int)
        c_geo["dd_disp"] = c_geo["drainage_density_km_km2"].fillna(0).round(4)
        c_geo["sin_disp"] = c_geo["sinuosity_index"].fillna(0).round(3)
        c_geo["area_disp"] = c_geo["drainage_area_km2"].fillna(0).round(1)
        folium.GeoJson(
            c_geo[["station_disp", "basin_disp", "order_disp", "dd_disp", "sin_disp", "area_disp", "fill_hex", "geometry"]].to_json(),
            name=c_layer_name,
            style_function=lambda feat, fo=c_fill_opacity, wt=c_weight, da=c_dash: {
                "fillColor": feat["properties"].get("fill_hex", "#0EA5E9"),
                "color": "#0369A1",
                "weight": wt,
                "fillOpacity": fo,
                **({"dashArray": da} if da else {}),
            },
            tooltip=folium.GeoJsonTooltip(
                fields=["station_disp", "basin_disp", "order_disp", "dd_disp", "sin_disp", "area_disp"],
                aliases=[
                    "Catchment Station:",
                    "River Basin:",
                    "Stream Order:",
                    "Drainage Density (km/km²):",
                    "Sinuosity Index:",
                    "Drainage Area (km²):",
                ],
                localize=True,
            ),
        ).add_to(m)

    if show_states and states_geo is not None:
        folium.GeoJson(
            states_geo[["shapeName", "geometry"]].to_json(),
            name="State / UT Boundaries",
            style_function=lambda _: {"fillOpacity": 0.0, "color": "#0F172A", "weight": 1.35},
        ).add_to(m)

    if show_rivers and rivers_geo is not None:
        folium.GeoJson(
            rivers_geo[["name", "geometry"]].to_json(),
            name="Major Rivers (Natural Earth)",
            style_function=lambda _: {"color": "#0284C7", "weight": 1.7, "opacity": 0.78},
        ).add_to(m)

    markers_fg = folium.FeatureGroup(name="Analyzed District Locations")
    for _, row in df_filtered.iterrows():
        color = UI_RISK_COLORS.get(row["risk_category"], RISK_COLORS.get(row["risk_category"], "#607D8B"))
        popup_html = (
            f"<div style='font-family:sans-serif;min-width:225px;color:#0F172A;'>"
            f"<b style='font-size:1.02rem;'>{row['location_name']}</b><br>"
            f"<b>Susceptibility:</b> {row['susceptibility_score']:.3f} "
            f"(<span style='color:{color};font-weight:700;'>{row['risk_category']}</span>)<br>"
            f"<hr style='margin:4px 0;'>"
            f"<b>Elevation:</b> {row['elevation_m']:.1f} m<br>"
            f"<b>Slope:</b> {row['slope_deg']:.2f}°<br>"
            f"<b>Annual Rainfall:</b> {row['rainfall_mm']:.0f} mm<br>"
            f"<b>River Distance:</b> {row['river_distance_km']:.1f} km<br>"
            f"<b>Land Cover:</b> {row['land_cover']}<br>"
            f"<hr style='margin:4px 0;'>"
            f"<b>IMD Events (1967–2023):</b> {int(row['imd_events'])}<br>"
            f"<b>Sat. Flooded Area:</b> {row['corrected_percent_flooded_area']:.2f}%"
            f"</div>"
        )
        folium.CircleMarker(
            location=[float(row["latitude"]), float(row["longitude"])],
            radius=5.0,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.86,
            weight=1.1,
            tooltip=f"{row['location_name']} | {row['risk_category']} ({row['susceptibility_score']:.2f})",
            popup=folium.Popup(popup_html, max_width=295),
        ).add_to(markers_fg)
    markers_fg.add_to(m)

    if show_indofloods and indo_df is not None:
        cwc_fg = folium.FeatureGroup(name="INDOFLOODS CWC Gauge Stations (External Validation)")
        for _, g in indo_df.iterrows():
            folium.CircleMarker(
                location=[float(g["latitude"]), float(g["longitude"])],
                radius=4.2,
                color="#0369A1",
                fill=True,
                fill_color="#38BDF8",
                fill_opacity=0.92,
                weight=1.2,
                tooltip=f"CWC Gauge: {g['station']} ({g['river']}) | Pred: {g['risk_category']} ({g['susceptibility_score']:.2f})",
            ).add_to(cwc_fg)
        cwc_fg.add_to(m)

    if show_villages and villages_df is not None and len(villages_df) > 0:
        filtered_ids = set(df_filtered["shapeID"].tolist())
        v_sub = villages_df[villages_df["shapeID"].isin(filtered_ids)].copy()
        if len(v_sub) > 1200:
            v_sub = v_sub.groupby("shapeID", group_keys=False).head(2).head(1200)
        if len(v_sub) > 0:
            use_cluster = len(v_sub) > 250
            v_parent = MarkerCluster(name="Village-Level Risk Layer (GeoNames)") if use_cluster else folium.FeatureGroup(name="Village-Level Risk Layer (GeoNames)")
            for _, v in v_sub.iterrows():
                v_color = UI_RISK_COLORS.get(v["risk_category"], "#38BDF8")
                v_slope = f"{v['slope_deg']:.2f}°" if "slope_deg" in v.index and pd.notna(v["slope_deg"]) else "N/A"
                v_rain = f"{v['rainfall_mm']:.0f} mm" if "rainfall_mm" in v.index and pd.notna(v["rainfall_mm"]) else "N/A"
                v_lc = str(v["land_cover"]) if "land_cover" in v.index and pd.notna(v["land_cover"]) else "N/A"
                v_popup = (
                    f"<div style='font-family:sans-serif;min-width:215px;color:#0F172A;'>"
                    f"<b>Village/Town:</b> {v['name']}<br>"
                    f"<b>District:</b> {v['district_name']}, {v['state_name']}<br>"
                    f"<b>Susceptibility:</b> {v['susceptibility_score']:.3f} ({v['risk_category']})<br>"
                    f"<hr style='margin:4px 0;'>"
                    f"<b>Elevation:</b> {v['elevation_m']:.0f} m | <b>Slope:</b> {v_slope}<br>"
                    f"<b>Rainfall:</b> {v_rain} | <b>River Dist:</b> {v['river_distance_km']:.1f} km<br>"
                    f"<b>Land Cover:</b> {v_lc}"
                    f"</div>"
                )
                folium.CircleMarker(
                    location=[float(v["latitude"]), float(v["longitude"])],
                    radius=4.0,
                    color="#0F172A",
                    fill=True,
                    fill_color=v_color,
                    fill_opacity=0.92,
                    weight=0.8,
                    tooltip=f"Village: {v['name']} ({v['district_name']}) | {v['risk_category']} ({v['susceptibility_score']:.2f})",
                    popup=folium.Popup(v_popup, max_width=270),
                ).add_to(v_parent)
            v_parent.add_to(m)

    folium.LayerControl(collapsed=True).add_to(m)
    return m


def main() -> None:
    inject_custom_css()
    data = load_dashboard_data()
    if not data:
        st.error("Processed datasets or trained models not found. Run `python -m src.run_pipeline` first.")
        st.stop()

    preds: pd.DataFrame = data["preds"]
    metrics: dict = data["metrics"]
    models = load_models()
    primary_model = metrics.get("primary_model", "random_forest")

    # Sidebar Navigation & Global Filters
    emblem_path = ASSETS_DIR / "hazard_emblem.png"
    if emblem_path.exists():
        sb_c1, sb_c2 = st.sidebar.columns([1.0, 2.3])
        with sb_c1:
            st.image(str(emblem_path), width=64)
        with sb_c2:
            st.markdown("### FloodSense AI")
            st.caption("Geo-Hazard & GIS Telemetry")
    else:
        st.sidebar.markdown("## 🌊 FloodSense AI")
        st.sidebar.caption("Geo-Hazard & Disaster Telemetry Console")

    section = st.sidebar.radio(
        "Navigate Section",
        [
            "1. Overview",
            "2. GIS Risk Map",
            "3. ML Model Comparison",
            "4. Environmental Analysis",
            "5. Prediction Explorer",
            "6. About & Limitations",
            "7. Six-Model Lab",
            "8. Data Processing & EDA",
        ],
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("Global Filters")
    active_model = st.sidebar.selectbox(
        "Susceptibility Model",
        options=list(MODEL_LABELS.keys()),
        index=list(MODEL_LABELS.keys()).index(primary_model) if primary_model in MODEL_LABELS else 3,
        format_func=lambda k: f"{MODEL_LABELS[k]} (Primary)" if k == primary_model else MODEL_LABELS[k],
    )
    st.sidebar.caption(MODEL_DESCRIPTIONS.get(active_model, ""))

    df_view = preds.copy()
    prob_col = f"prob_{active_model}"
    if prob_col in df_view.columns:
        df_view["susceptibility_score"] = df_view[prob_col]
        df_view["risk_category"] = [classify_risk_level(float(p)) for p in df_view["susceptibility_score"]]

    selected_risks = st.sidebar.multiselect(
        "Risk Categories",
        options=["Low", "Moderate", "High"],
        default=["Low", "Moderate", "High"],
    )
    all_regions = sorted(df_view["macro_region"].dropna().unique().tolist()) if "macro_region" in df_view.columns else []
    selected_regions = (
        st.sidebar.multiselect("Macro-Region (optional)", options=all_regions, default=[])
        if all_regions
        else []
    )
    all_states = sorted(df_view["state_name"].unique().tolist())
    selected_states = st.sidebar.multiselect("Filter by State / UT (optional)", options=all_states, default=[])

    with st.sidebar.expander("Environmental Filters", expanded=False):
        max_elev_bound = int(np.ceil(float(df_view["elevation_m"].max())))
        elev_limit = st.slider("Max Elevation (m)", min_value=0, max_value=max_elev_bound, value=max_elev_bound, step=50)
        max_slope_bound = float(np.ceil(float(df_view["slope_deg"].max())))
        slope_limit = st.slider("Max Terrain Slope (°)", min_value=0.0, max_value=max_slope_bound, value=max_slope_bound, step=0.5)
        max_rain_bound = int(np.ceil(float(df_view["rainfall_mm"].max())))
        min_rain = st.slider("Min Annual Rainfall (mm)", min_value=0, max_value=max_rain_bound, value=0, step=50)
        max_rdist_bound = int(np.ceil(float(df_view["river_distance_km"].max())))
        rdist_limit = st.slider("Max River Distance (km)", min_value=0, max_value=max_rdist_bound, value=max_rdist_bound, step=5)
        all_land_covers = sorted(df_view["land_cover"].dropna().unique().tolist())
        selected_land_covers = st.multiselect(
            "Land Cover Classes (optional)",
            options=all_land_covers,
            default=[],
        )

    df_filtered = df_view[
        (df_view["risk_category"].isin(selected_risks))
        & (df_view["elevation_m"] <= elev_limit)
        & (df_view["slope_deg"] <= slope_limit)
        & (df_view["rainfall_mm"] >= min_rain)
        & (df_view["river_distance_km"] <= rdist_limit)
    ].copy()
    if selected_land_covers:
        df_filtered = df_filtered[df_filtered["land_cover"].isin(selected_land_covers)].copy()
    if selected_regions:
        df_filtered = df_filtered[df_filtered["macro_region"].isin(selected_regions)].copy()
    if selected_states:
        df_filtered = df_filtered[df_filtered["state_name"].isin(selected_states)].copy()

    st.sidebar.markdown("---")
    sidebar_art = ASSETS_DIR / "gis_pipeline_art.png"
    if sidebar_art.exists():
        st.sidebar.image(str(sidebar_art), width="stretch")
    st.sidebar.markdown(
        """
        <div style="
            background: linear-gradient(135deg, #FFFFFF 0%, #F0F9FF 100%);
            border: 1px solid #CBD5E1;
            border-left: 4px solid #0284C7;
            border-radius: 10px;
            padding: 0.8rem 0.95rem;
            box-shadow: 0 3px 10px rgba(15, 23, 42, 0.05);
            margin-top: 0.35rem;
        ">
            <div style="font-size:0.86rem;font-style:italic;color:#1E293B;line-height:1.45;">
                “Everything happens somewhere—when we map terrain, rivers, and rainfall together, data becomes foresight.”
            </div>
            <div style="font-size:0.75rem;font-weight:700;color:#0284C7;margin-top:0.4rem;letter-spacing:0.03em;">
                — FloodSense Geo-Intelligence Lab
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Hero Header Banner (Flood & Geo-Hazard Command Center)
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hazard-status-bar">
                <span><span class="hazard-dot"></span>GEO-HAZARD COMMAND GRID • HYDROLOGICAL &amp; TERRAIN TELEMETRY</span>
                <span>INDIA ADM2 + VILLAGE MONITORING</span>
            </div>
            <div class="hero-title">🌊 FloodSense AI — Geo-Hazard &amp; Flood Susceptibility Command</div>
            <div class="hero-subtitle">
                Multi-hazard geospatial intelligence integrating Copernicus DEM terrain, NASA POWER rainfall,
                ESA WorldCover, Natural Earth rivers, and India Flood Inventory / INDOFLOODS archives.
            </div>
            <div class="pill-row">
                <span class="hero-pill-alert">Active Model: {MODEL_LABELS[active_model]} (Spatial CV OOF)</span>
                <span class="hero-pill">CRS: WGS 84 (EPSG:4326) &amp; EPSG:7755</span>
                <span class="hero-pill">Low &lt; {RISK_LOW_MAX:.2f} • Mod {RISK_LOW_MAX:.2f}–&lt;{RISK_MOD_MAX:.2f} • High ≥ {RISK_MOD_MAX:.2f}</span>
                <span class="hero-pill">Monitored Districts: {len(df_filtered):,}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # =========================================================================
    # SECTION 1: OVERVIEW
    # =========================================================================
    if section == "1. Overview":
        banner_path = ASSETS_DIR / "hero_banner.png"
        if banner_path.exists():
            st.image(
                str(banner_path),
                caption="Hydrological Flow, Satellite Radar & Seismic Terrain Contour Intelligence",
                width="stretch",
            )
        st.subheader("Platform Overview & Risk Distribution")

        total_locs = len(df_filtered)
        low_cnt = int((df_filtered["risk_category"] == "Low").sum())
        mod_cnt = int((df_filtered["risk_category"] == "Moderate").sum())
        high_cnt = int((df_filtered["risk_category"] == "High").sum())

        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(
            render_kpi_card("Total Analyzed Locations", f"{total_locs:,}", "Indian ADM2 Districts", "#38BDF8", "rgba(56, 189, 248, 0.16)"),
            unsafe_allow_html=True,
        )
        c2.markdown(
            render_kpi_card("Low Risk (< 0.33)", f"{low_cnt:,}", f"{(100*low_cnt/max(total_locs,1)):.1f}% of filtered", "#22C55E", "rgba(34, 197, 94, 0.16)"),
            unsafe_allow_html=True,
        )
        c3.markdown(
            render_kpi_card("Moderate Risk (0.33 to <0.66)", f"{mod_cnt:,}", f"{(100*mod_cnt/max(total_locs,1)):.1f}% of filtered", "#F59E0B", "rgba(245, 158, 11, 0.16)"),
            unsafe_allow_html=True,
        )
        c4.markdown(
            render_kpi_card("High Risk (≥ 0.66)", f"{high_cnt:,}", f"{(100*high_cnt/max(total_locs,1)):.1f}% of filtered", "#EF4444", "rgba(239, 68, 68, 0.18)"),
            unsafe_allow_html=True,
        )

        col_l, col_r = st.columns([1.05, 1.25])
        with col_l:
            dist_counts = (
                df_filtered["risk_category"]
                .value_counts()
                .reindex(["Low", "Moderate", "High"], fill_value=0)
                .reset_index()
            )
            dist_counts.columns = ["Risk Level", "Locations"]
            fig_pie = px.pie(
                dist_counts,
                names="Risk Level",
                values="Locations",
                color="Risk Level",
                color_discrete_map=UI_RISK_COLORS,
                hole=0.52,
                title="Overall Flood Susceptibility Risk Distribution",
            )
            fig_pie.update_traces(textinfo="label+percent+value")
            st.plotly_chart(style_plotly(fig_pie), width="stretch")

        with col_r:
            state_summary = (
                df_filtered.groupby("state_name", as_index=False)
                .agg(
                    districts=("district_name", "count"),
                    mean_score=("susceptibility_score", "mean"),
                    high_risk_count=("risk_category", lambda s: int((s == "High").sum())),
                )
                .sort_values("mean_score", ascending=False)
                .head(15)
            )
            fig_state = px.bar(
                state_summary,
                x="mean_score",
                y="state_name",
                orientation="h",
                color="mean_score",
                color_continuous_scale=["#22C55E", "#F59E0B", "#EF4444"],
                range_color=[0, 1],
                labels={"mean_score": "Mean Susceptibility Score", "state_name": "State / UT"},
                title="Top 15 States/UTs by Mean District Flood Susceptibility",
            )
            fig_state.update_layout(yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(style_plotly(fig_state), width="stretch")

        st.subheader("District-Level Susceptibility Summary & CSV Export")
        display_cols = [
            "district_name",
            "state_name",
            "susceptibility_score",
            "risk_category",
            "elevation_m",
            "slope_deg",
            "rainfall_mm",
            "river_distance_km",
            "land_cover",
            "imd_events",
            "corrected_percent_flooded_area",
        ]
        st.dataframe(
            df_filtered[display_cols].sort_values("susceptibility_score", ascending=False),
            width="stretch",
            height=340,
        )
        st.download_button(
            "Download Filtered Predictions (CSV)",
            data=df_filtered[display_cols].to_csv(index=False).encode("utf-8"),
            file_name="floodsense_predictions_report.csv",
            mime="text/csv",
        )

    # =========================================================================
    # SECTION 2: GIS RISK MAP (Real-Time + District & Village-Level)
    # =========================================================================
    elif section == "2. GIS Risk Map":
        st.subheader("Real-Time GIS Flood Risk & Environmental Factor Map")
        st.caption(
            "Select any available environmental or drainage factor below to recolor the GIS polygons, "
            "or click any district, village, catchment, or coordinate to inspect static ML susceptibility, "
            "drainage characteristics, and live Open-Meteo rainfall + GloFAS river discharge."
        )
        gis_layers = load_gis_layers()
        dist_geo = gis_layers["dist_geo"]
        catchments_geo = gis_layers["catchments_geo"]

        avail_factors = get_available_gis_factors(dist_geo=dist_geo, catchments_geo=catchments_geo)
        factor_keys = list(avail_factors.keys())
        f_col1, f_col2 = st.columns([1.4, 2.0])
        with f_col1:
            selected_factor_key = st.selectbox(
                "Map Environmental / Hydrological Factor (Dataset-Aware)",
                options=factor_keys,
                index=0 if factor_keys else None,
                format_func=lambda k: avail_factors[k]["label"],
                help="Only factors backed by non-null columns in the loaded GeoJSON datasets are listed here.",
            )
        with f_col2:
            avail_names = ", ".join(spec["label"] for spec in avail_factors.values())
            st.info(
                f"**{len(avail_factors)} selectable map factors detected** from loaded datasets: {avail_names}",
            )

        active_factor = avail_factors.get(selected_factor_key) if selected_factor_key else None
        if active_factor is not None:
            legend_src = dist_geo[dist_geo["shapeID"].isin(set(df_filtered["shapeID"].tolist()))] if (active_factor["source"] == "district" and dist_geo is not None) else catchments_geo
            legend_vals = legend_src[active_factor["column"]] if (legend_src is not None and active_factor["column"] in legend_src.columns) else None
            st.markdown(_render_gis_legend_html(active_factor, legend_vals), unsafe_allow_html=True)

        m_col1, m_col2, m_col3, m_col4, m_col5, m_col6 = st.columns(6)
        show_districts = m_col1.checkbox("District Zones", value=True)
        show_villages = m_col2.checkbox("Villages (4,288)", value=True)
        show_states = m_col3.checkbox("State Borders", value=True)
        show_rivers = m_col4.checkbox("Major Rivers", value=True)
        catchment_default = bool(active_factor and active_factor["source"] == "catchment")
        show_catchments = m_col5.checkbox(
            f"Drainage ({len(catchments_geo) if catchments_geo is not None else 0})",
            value=catchment_default,
            disabled=catchments_geo is None,
            help="Toggle INDOFLOODS river catchment polygons with stream order, drainage density, and sinuosity metrics.",
        )
        show_indo = m_col6.checkbox("CWC Gauges (155)", value=False)

        live_on_click = st.checkbox(
            "Fetch Live Open-Meteo Rainfall & GloFAS River Discharge when clicking an area",
            value=True,
        )

        fmap = build_folium_map(
            df_filtered=df_filtered,
            dist_geo=dist_geo,
            states_geo=gis_layers["states_geo"],
            rivers_geo=gis_layers["rivers_geo"],
            indo_df=data["indo"],
            villages_df=data.get("villages"),
            show_districts=show_districts,
            show_states=show_states,
            show_rivers=show_rivers,
            show_villages=show_villages,
            show_indofloods=show_indo,
            catchments_geo=catchments_geo,
            show_catchments=show_catchments,
            factor_spec=active_factor,
        )

        map_state = st_folium(
            fmap,
            height=580,
            width=None,
            use_container_width=True,
            returned_objects=["last_clicked", "last_object_clicked"],
        )

        # Resolve either marker click or arbitrary polygon/area click
        click_pt = None
        if isinstance(map_state, dict):
            click_pt = map_state.get("last_object_clicked") or map_state.get("last_clicked")

        if click_pt and "lat" in click_pt and "lng" in click_pt and len(df_filtered) > 0:
            clat, clng = float(click_pt["lat"]), float(click_pt["lng"])
            resolved = lookup_clicked_area(
                clat,
                clng,
                preds_df=df_filtered,
                dist_geo=dist_geo,
                villages_df=data.get("villages"),
                catchments_geo=catchments_geo,
            )
            dist_row = resolved["district_row"]
            vill_row = resolved["village_row"]
            catch_row = resolved.get("catchment_row")

            if dist_row is not None:
                st.markdown("---")
                st.subheader(f"Clicked Area Risk Intelligence: {dist_row['location_name']}")

                live_cond = fetch_live_flood_conditions(clat, clng) if live_on_click else {"available": False}
                dyn = compute_dynamic_realtime_risk(
                    baseline_score=float(dist_row["susceptibility_score"]),
                    precip_7d_mm=live_cond.get("forecast_7d_rain_mm"),
                    current_precip_mm=live_cond.get("current_precip_mm"),
                    river_discharge_m3s=live_cond.get("river_discharge_m3s"),
                )

                sc1, sc2, sc3, sc4, sc5 = st.columns(5)
                b_accent = UI_RISK_COLORS.get(dist_row["risk_category"], "#38BDF8")
                d_accent = UI_RISK_COLORS.get(dyn["dynamic_risk"], "#38BDF8")
                sc1.markdown(
                    render_kpi_card("District ML Score", f"{dist_row['susceptibility_score']:.3f}", f"{dist_row['risk_category']} Risk", b_accent, f"{b_accent}33"),
                    unsafe_allow_html=True,
                )
                sc2.markdown(
                    render_kpi_card("Real-Time Dynamic", f"{dyn['dynamic_score']:.3f}", f"{dyn['dynamic_risk']} (+{dyn['weather_modifier']:.2f})", d_accent, f"{d_accent}33"),
                    unsafe_allow_html=True,
                )
                if vill_row is not None:
                    v_accent = UI_RISK_COLORS.get(vill_row["risk_category"], "#38BDF8")
                    sc3.markdown(
                        render_kpi_card(f"Village: {vill_row['name']}", f"{vill_row['susceptibility_score']:.3f}", f"{vill_row['risk_category']} • {vill_row['elevation_m']:.0f}m", v_accent, f"{v_accent}33"),
                        unsafe_allow_html=True,
                    )
                else:
                    sc3.metric("Elevation", f"{dist_row['elevation_m']:.1f} m")

                rain_7d_txt = f"{live_cond['forecast_7d_rain_mm']:.1f} mm" if live_cond.get("forecast_7d_rain_mm") is not None else "N/A"
                q_txt = f"{live_cond['river_discharge_m3s']:.1f} m³/s" if live_cond.get("river_discharge_m3s") is not None else "N/A"
                sc4.markdown(
                    render_kpi_card("7-Day Forecast Rain", rain_7d_txt, "Open-Meteo Live", "#38BDF8", "rgba(56,189,248,0.16)"),
                    unsafe_allow_html=True,
                )
                sc5.markdown(
                    render_kpi_card("River Discharge", q_txt, "GloFAS Live Feed", "#38BDF8", "rgba(56,189,248,0.16)"),
                    unsafe_allow_html=True,
                )

                if catch_row is not None:
                    st.markdown(
                        f"<div class='section-card'>"
                        f"<b>Enclosing Drainage Catchment (INDOFLOODS):</b> {catch_row['station']} ({catch_row['basin']} Basin)<br>"
                        f"<b>Stream Order:</b> <code>{int(catch_row['stream_order']) if pd.notna(catch_row['stream_order']) else 'N/A'}</code> | "
                        f"<b>Drainage Density:</b> <code>{catch_row['drainage_density_km_km2']:.4f} km/km²</code> | "
                        f"<b>Sinuosity Index:</b> <code>{catch_row['sinuosity_index']:.3f}</code> | "
                        f"<b>Catchment Area:</b> <code>{catch_row['drainage_area_km2']:,.1f} km²</code> | "
                        f"<b>Relief:</b> <code>{catch_row['catchment_relief_m']:.0f} m</code>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

                if live_cond.get("available") and live_cond.get("daily_dates"):
                    fc_df = pd.DataFrame(
                        {"Date": live_cond["daily_dates"], "Precipitation (mm)": live_cond["daily_rain_mm"]}
                    )
                    fig_fc = px.bar(
                        fc_df,
                        x="Date",
                        y="Precipitation (mm)",
                        color_discrete_sequence=["#38BDF8"],
                        title=f"Live 7-Day Precipitation Forecast at ({clat:.3f}°N, {clng:.3f}°E)",
                    )
                    st.plotly_chart(style_plotly(fig_fc), width="stretch")

        with st.expander("Inspect Spatial Join Output Table (District + Village + Drainage Catchments)"):
            sjoin_cols = [
                "location_name",
                "latitude",
                "longitude",
                "joined_district",
                "joined_state",
                "elevation_m",
                "slope_deg",
                "rainfall_mm",
                "river_distance_km",
                "land_cover",
                "district_area_km2",
                "susceptibility_score",
                "risk_category",
            ]
            avail_cols = [c for c in sjoin_cols if c in df_filtered.columns]
            st.dataframe(df_filtered[avail_cols].head(50), width="stretch")
            if data.get("villages") is not None:
                st.markdown("**Village-Level Sample (Filtered Districts)**")
                v_filt = data["villages"][data["villages"]["shapeID"].isin(set(df_filtered["shapeID"].tolist()))]
                st.dataframe(
                    v_filt[["name", "district_name", "state_name", "elevation_m", "slope_deg", "rainfall_mm", "river_distance_km", "land_cover", "susceptibility_score", "risk_category"]].head(100),
                    width="stretch",
                )
            if catchments_geo is not None and len(catchments_geo) > 0:
                st.markdown("**INDOFLOODS Drainage Catchments (155 Gauged Basins)**")
                st.dataframe(
                    catchments_geo[["gauge_id", "station", "river", "basin", "state", "stream_order", "drainage_area_km2", "drainage_density_km_km2", "sinuosity_index", "catchment_relief_m", "land_cover"]].head(100),
                    width="stretch",
                )

    # =========================================================================
    # SECTION 3: ML MODEL COMPARISON
    # =========================================================================
    elif section == "3. ML Model Comparison":
        st.subheader("Machine Learning Model Evaluation & Comparison")
        st.info(
            f"**Spatial Validation Protocol:** {metrics.get('validation_strategy')} | "
            f"Held-out Unseen Test States ({len(metrics.get('holdout_test_states', []))} states, "
            f"{metrics.get('holdout_test_size', 0)} districts): "
            f"{', '.join(metrics.get('holdout_test_states', []))}"
        )

        eval_mode = st.radio(
            "Evaluation Split View",
            ["5-Fold State-Grouped Spatial CV (All Districts OOF)", "Held-Out Unseen States Test Set"],
            horizontal=True,
        )
        split_key = "spatial_cv_oof" if "Spatial CV" in eval_mode else "holdout_test"

        rows = []
        avail_models = [(k, lbl) for k, lbl in MODEL_LABELS.items() if k in metrics["models"]]
        for m_key, m_label in avail_models:
            m_res = metrics["models"][m_key][split_key]
            tr_res = metrics["models"][m_key].get("holdout_train")
            row_dict = {
                "Model": m_label,
                "Description": MODEL_DESCRIPTIONS.get(m_key, ""),
            }
            if tr_res is not None:
                row_dict["Train Accuracy (Holdout Split)"] = tr_res["accuracy"]
            row_dict["Test Accuracy"] = m_res["accuracy"]
            if tr_res is not None:
                row_dict["Generalization Gap"] = round(tr_res["accuracy"] - m_res["accuracy"], 4)
            row_dict.update(
                {
                    "Precision": m_res["precision"],
                    "Recall": m_res["recall"],
                    "F1-Score": m_res["f1_score"],
                    "ROC-AUC": m_res["roc_auc"],
                    "Brier Score": m_res["brier_score"],
                }
            )
            rows.append(row_dict)
        comp_df = pd.DataFrame(rows)
        st.dataframe(
            comp_df.style.highlight_max(
                subset=["Test Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
                color="#DCFCE7",
            ),
            width="stretch",
            hide_index=True,
        )

        # Training vs. Held-Out Test Performance Chart
        if "Train Accuracy (Holdout Split)" in comp_df.columns:
            tv_df = comp_df.melt(
                id_vars="Model",
                value_vars=["Train Accuracy (Holdout Split)", "Test Accuracy"],
                var_name="Split",
                value_name="Accuracy",
            )
            fig_tv = px.bar(
                tv_df,
                x="Model",
                y="Accuracy",
                color="Split",
                barmode="group",
                range_y=[0, 1.05],
                color_discrete_sequence=["#64748B", "#38BDF8"],
                title="Training Performance vs. Held-Out Test Performance (Overfitting Check)",
            )
            st.plotly_chart(style_plotly(fig_tv), width="stretch")

        melt_df = comp_df.melt(
            id_vars="Model",
            value_vars=["Precision", "Recall", "F1-Score", "ROC-AUC"],
            var_name="Metric",
            value_name="Score",
        )
        fig_cmp = px.bar(
            melt_df,
            x="Metric",
            y="Score",
            color="Model",
            barmode="group",
            range_y=[0, 1],
            color_discrete_sequence=["#38BDF8", "#A855F7", "#22C55E", "#F59E0B", "#EC4899", "#14B8A6"],
            title=f"Model Performance Comparison ({eval_mode})",
        )
        st.plotly_chart(style_plotly(fig_cmp), width="stretch")

        st.subheader("Confusion Matrices")
        for start in range(0, len(avail_models), 3):
            batch = avail_models[start : start + 3]
            cm_cols = st.columns(len(batch))
            for idx, (m_key, m_label) in enumerate(batch):
                cm = np.array(metrics["models"][m_key][split_key]["confusion_matrix"])
                fig_cm = px.imshow(
                    cm,
                    text_auto=True,
                    x=["Pred: Non-Flooded (0)", "Pred: Flooded (1)"],
                    y=["True: Non-Flooded (0)", "True: Flooded (1)"],
                    color_continuous_scale="Teal",
                    title=m_label,
                )
                fig_cm.update_layout(coloraxis_showscale=False, height=290)
                cm_cols[idx].plotly_chart(style_plotly(fig_cm), width="stretch")

        col_shap, col_cal = st.columns(2)
        with col_shap:
            st.subheader("SHAP Global Feature Importance")
            shap_imp = pd.DataFrame(metrics.get("shap_global_importance", [])).head(10)
            if not shap_imp.empty:
                fig_shap = px.bar(
                    shap_imp,
                    x="mean_abs_shap",
                    y="feature",
                    orientation="h",
                    color="mean_abs_shap",
                    color_continuous_scale=["#0284C7", "#38BDF8", "#7DD3FC"],
                    title=f"Mean |SHAP| Impact ({MODEL_LABELS.get(metrics.get('shap_model', 'random_forest'), 'Model')})",
                    labels={"mean_abs_shap": "Mean |SHAP value|", "feature": "Feature"},
                )
                fig_shap.update_layout(yaxis={"categoryorder": "total ascending"}, coloraxis_showscale=False)
                st.plotly_chart(style_plotly(fig_shap), width="stretch")

        with col_cal:
            st.subheader("Probability Calibration & Threshold Evaluation")
            fig_cal = go.Figure()
            fig_cal.add_trace(
                go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfectly Calibrated", line=dict(dash="dash", color="#94A3B8"))
            )
            cal_colors = {
                "logistic_regression": "#38BDF8",
                "decision_tree": "#A855F7",
                "random_forest": "#22C55E",
                "xgboost": "#F59E0B",
                "svm": "#EC4899",
                "knn": "#14B8A6",
            }
            for m_key, m_label in avail_models:
                cal = metrics["models"][m_key]["calibration"]
                fig_cal.add_trace(
                    go.Scatter(
                        x=cal["mean_predicted_prob"],
                        y=cal["fraction_of_positives"],
                        mode="lines+markers",
                        name=m_label,
                        line=dict(color=cal_colors.get(m_key, "#38BDF8"), width=2.2),
                    )
                )
            fig_cal.update_layout(
                title="Reliability Diagram (Out-of-Fold Probabilities)",
                xaxis_title="Mean Predicted Susceptibility Probability",
                yaxis_title="Observed Positive Flood Fraction",
            )
            st.plotly_chart(style_plotly(fig_cal), width="stretch")

        st.subheader("Risk Threshold Verification & External Hydrological Validation")
        t_col, v_col = st.columns(2)
        with t_col:
            thresh_df = pd.DataFrame(metrics.get("threshold_evaluation", []))
            st.markdown("**Observed Flood Incidence Inside Risk Categories**")
            st.dataframe(thresh_df, width="stretch")

        with v_col:
            indo_val = metrics.get("indofloods_external_validation", {})
            ablation = metrics.get("ablation_env_only_rf_oof", {})
            st.markdown("**External & Ablation Checks**")
            if indo_val:
                st.success(
                    f"**INDOFLOODS External Validation ({indo_val['n_cwc_gauges']} CWC Flood Gauges):** "
                    f"**{indo_val['pct_moderate_or_high']}%** classified as Moderate/High risk "
                    f"(Mean score: **{indo_val['mean_susceptibility_score']:.3f}**)."
                )
            if ablation:
                st.info(
                    f"**Environmental-Only Ablation (Random Forest without Lat/Lon):** "
                    f"Accuracy={ablation['accuracy']:.3f}, F1={ablation['f1_score']:.3f}, ROC-AUC={ablation['roc_auc']:.3f} — "
                    "confirms the model learns physical terrain & climate drivers rather than memorizing coordinates."
                )

    # =========================================================================
    # SECTION 4: ENVIRONMENTAL ANALYSIS
    # =========================================================================
    elif section == "4. Environmental Analysis":
        st.subheader("Exploratory Environmental & Spatial Analysis")

        e1, e2 = st.columns(2)
        with e1:
            fig_rain = px.histogram(
                df_filtered,
                x="rainfall_mm",
                color="flood_label",
                barmode="overlay",
                nbins=35,
                color_discrete_map={0: "#22C55E", 1: "#EF4444"},
                labels={"flood_label": "Observed Flood Label", "rainfall_mm": "Annual Rainfall (mm)"},
                title="Annual Rainfall Distribution by Flood Label",
            )
            st.plotly_chart(style_plotly(fig_rain), width="stretch")

        with e2:
            fig_elev = px.histogram(
                df_filtered,
                x="elevation_m",
                color="flood_label",
                barmode="overlay",
                nbins=35,
                color_discrete_map={0: "#22C55E", 1: "#EF4444"},
                labels={"flood_label": "Observed Flood Label", "elevation_m": "Elevation (m)"},
                title="Terrain Elevation Distribution by Flood Label",
            )
            st.plotly_chart(style_plotly(fig_elev), width="stretch")

        e3, e4 = st.columns(2)
        with e3:
            fig_slope = px.box(
                df_filtered,
                x="risk_category",
                y="slope_deg",
                color="risk_category",
                category_orders={"risk_category": ["Low", "Moderate", "High"]},
                color_discrete_map=UI_RISK_COLORS,
                labels={"slope_deg": "Terrain Slope (degrees)", "risk_category": "Predicted Risk"},
                title="Terrain Slope Distribution across Risk Categories",
            )
            st.plotly_chart(style_plotly(fig_slope), width="stretch")

        with e4:
            fig_river = px.box(
                df_filtered,
                x="risk_category",
                y="river_distance_km",
                color="risk_category",
                category_orders={"risk_category": ["Low", "Moderate", "High"]},
                color_discrete_map=UI_RISK_COLORS,
                labels={"river_distance_km": "Distance to Nearest River (km)", "risk_category": "Predicted Risk"},
                title="Nearest River Distance Analysis across Risk Categories",
            )
            st.plotly_chart(style_plotly(fig_river), width="stretch")

        e5, e6 = st.columns(2)
        with e5:
            lc_df = (
                df_filtered.groupby(["land_cover", "risk_category"], as_index=False)
                .size()
                .rename(columns={"size": "count"})
            )
            fig_lc = px.bar(
                lc_df,
                x="land_cover",
                y="count",
                color="risk_category",
                color_discrete_map=UI_RISK_COLORS,
                category_orders={"risk_category": ["Low", "Moderate", "High"]},
                title="Land-Cover Class Distribution by Risk Level",
                labels={"land_cover": "ESA WorldCover Class", "count": "District Count"},
            )
            fig_lc.update_xaxes(tickangle=25)
            st.plotly_chart(style_plotly(fig_lc), width="stretch")

        with e6:
            corr_cols = [
                "elevation_m",
                "slope_deg",
                "rainfall_mm",
                "river_distance_km",
                "corrected_percent_flooded_area",
                "imd_events",
                "susceptibility_score",
            ]
            corr_mat = df_filtered[corr_cols].corr().round(2)
            fig_corr = px.imshow(
                corr_mat,
                text_auto=True,
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                title="Environmental Feature & Susceptibility Correlation Matrix",
            )
            st.plotly_chart(style_plotly(fig_corr), width="stretch")

    # =========================================================================
    # SECTION 5: PREDICTION EXPLORER
    # =========================================================================
    elif section == "5. Prediction Explorer":
        st.subheader("Location Prediction Explorer & Scenario Simulator")

        tab_loc, tab_sim = st.tabs(["Inspect Existing Location", "Custom Environmental What-If Simulator"])

        with tab_loc:
            loc_options = sorted(df_view["location_name"].tolist())
            selected_loc = st.selectbox("Select District Location", options=loc_options, index=0)
            row = df_view[df_view["location_name"] == selected_loc].iloc[0]

            top_l, top_r = st.columns([1.1, 1.4])
            with top_l:
                accent = UI_RISK_COLORS.get(row["risk_category"], "#38BDF8")
                st.markdown(
                    render_kpi_card(
                        row["location_name"],
                        f"{row['susceptibility_score']:.4f}",
                        f"{row['risk_category']} Risk Category",
                        accent,
                        f"{accent}33",
                    ),
                    unsafe_allow_html=True,
                )
                st.markdown(render_risk_badge(row["risk_category"]), unsafe_allow_html=True)
                st.markdown(
                    f"""
                    <div class="section-card" style="margin-top:0.75rem;">
                    <b>Model Input Features (7 Environmental &amp; Spatial Parameters):</b><br>
                    • <b>latitude / longitude:</b> <code>{row['latitude']:.4f}°N, {row['longitude']:.4f}°E</code><br>
                    • <b>elevation_m (Copernicus DEM):</b> <code>{row['elevation_m']:.1f} m</code><br>
                    • <b>slope_deg (3×3 Horn):</b> <code>{row['slope_deg']:.2f}°</code><br>
                    • <b>rainfall_mm (NASA POWER):</b> <code>{row['rainfall_mm']:.0f} mm/yr</code><br>
                    • <b>river_distance_km (Natural Earth, EPSG:7755):</b> <code>{row['river_distance_km']:.2f} km</code><br>
                    • <b>land_cover (ESA WorldCover 10m):</b> <code>{row['land_cover']}</code><br>
                    <hr style="border-color:rgba(148,163,184,0.2);margin:6px 0;">
                    <b>Reference Archive Observations (Not Model Inputs):</b><br>
                    • <b>Monsoon (JJAS) Rainfall:</b> <code>{row['monsoon_rainfall_mm']:.0f} mm</code> | <b>IMD Events:</b> <code>{int(row['imd_events'])}</code> | <b>Sat. Flooded Area:</b> <code>{row['corrected_percent_flooded_area']:.2f}%</code>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                loc_features = pd.DataFrame([row[FEATURE_COLUMNS].to_dict()])
                m_probs = pd.DataFrame(
                    [
                        {
                            "Model": MODEL_LABELS[k],
                            "Spatial CV (OOF)": round(float(row[f"prob_{k}"]), 4),
                            "Live Model predict_proba": round(float(models[k].predict_proba(loc_features[FEATURE_COLUMNS])[:, 1][0]), 4)
                            if k in models
                            else None,
                            "Risk Category": classify_risk_level(float(row[f"prob_{k}"])),
                        }
                        for k in MODEL_LABELS
                        if f"prob_{k}" in row.index
                    ]
                )
                st.dataframe(m_probs, width="stretch", hide_index=True)

            with top_r:
                shap_df = data.get("shap")
                if shap_df is not None and row["shapeID"] in shap_df["shapeID"].values:
                    s_row = shap_df[shap_df["shapeID"] == row["shapeID"]].drop(columns=["shapeID"]).iloc[0]
                    s_top = (
                        pd.DataFrame({"Feature": s_row.index, "SHAP Impact": s_row.values})
                        .assign(abs_val=lambda d: d["SHAP Impact"].abs())
                        .sort_values("abs_val", ascending=False)
                        .head(8)
                    )
                    fig_local_shap = px.bar(
                        s_top,
                        x="SHAP Impact",
                        y="Feature",
                        orientation="h",
                        color=s_top["SHAP Impact"] > 0,
                        color_discrete_map={True: "#EF4444", False: "#22C55E"},
                        title="Local SHAP Feature Contributions (+ Increases Susceptibility)",
                    )
                    fig_local_shap.update_layout(showlegend=False, yaxis={"categoryorder": "total ascending"})
                    st.plotly_chart(style_plotly(fig_local_shap), width="stretch")

                if st.button("Fetch Live 30-Day Rainfall (NASA POWER API)", key="live_rain_btn"):
                    with st.spinner("Querying NASA POWER daily precipitation..."):
                        recent_rain = fetch_recent_nasa_power_rainfall(float(row["latitude"]), float(row["longitude"]), days=30)
                    if recent_rain is not None and not recent_rain.empty:
                        fig_live = px.bar(
                            recent_rain,
                            x="date",
                            y="precip_mm_day",
                            color_discrete_sequence=["#38BDF8"],
                            title=f"Recent 30-Day Daily Precipitation at {row['district_name']} (NASA POWER)",
                            labels={"date": "Date", "precip_mm_day": "Precipitation (mm/day)"},
                        )
                        st.plotly_chart(style_plotly(fig_live), width="stretch")
                    else:
                        st.warning("Could not retrieve live NASA POWER data right now (check internet connection).")

        with tab_sim:
            st.markdown("Test how environmental parameters affect the trained model's `predict_proba` output.")
            s1, s2, s3 = st.columns(3)
            sim_lat = s1.number_input("Latitude (°N)", min_value=6.0, max_value=38.0, value=25.60, step=0.1)
            sim_lon = s2.number_input("Longitude (°E)", min_value=68.0, max_value=98.0, value=85.10, step=0.1)
            sim_elev = s3.slider("Elevation (m)", min_value=0.0, max_value=4000.0, value=55.0, step=5.0)
            sim_slope = s1.slider("Slope (degrees)", min_value=0.0, max_value=45.0, value=0.6, step=0.1)
            sim_rain = s2.slider("Annual Rainfall (mm)", min_value=100.0, max_value=4500.0, value=1250.0, step=25.0)
            sim_rdist = s3.slider("River Distance (km)", min_value=0.0, max_value=250.0, value=12.0, step=1.0)
            lc_choices = sorted(df_view["land_cover"].unique().tolist())
            sim_lc = st.selectbox("Land Cover Class", options=lc_choices, index=lc_choices.index("Cropland") if "Cropland" in lc_choices else 0)

            sim_df = pd.DataFrame(
                [
                    {
                        "latitude": sim_lat,
                        "longitude": sim_lon,
                        "elevation_m": sim_elev,
                        "slope_deg": sim_slope,
                        "rainfall_mm": sim_rain,
                        "river_distance_km": sim_rdist,
                        "land_cover": sim_lc,
                    }
                ]
            )
            if models:
                st.subheader("Live Model Predictions for Custom Input")
                model_items = list(models.items())
                for start in range(0, len(model_items), 3):
                    batch = model_items[start : start + 3]
                    sim_cols = st.columns(len(batch))
                    for idx, (m_key, m_pipe) in enumerate(batch):
                        prob = float(m_pipe.predict_proba(sim_df[FEATURE_COLUMNS])[:, 1][0])
                        risk = classify_risk_level(prob)
                        accent = UI_RISK_COLORS.get(risk, "#38BDF8")
                        with sim_cols[idx]:
                            st.markdown(
                                render_kpi_card(
                                    MODEL_LABELS[m_key],
                                    f"{prob:.4f}",
                                    f"{risk} Risk • {MODEL_DESCRIPTIONS.get(m_key, '')}",
                                    accent,
                                    f"{accent}33",
                                ),
                                unsafe_allow_html=True,
                            )

    # =========================================================================
    # SECTION 6: ABOUT & LIMITATIONS
    # =========================================================================
    elif section == "6. About & Limitations":
        st.subheader("About FloodSense AI, Methodology & Limitations")
        art_path = ASSETS_DIR / "gis_pipeline_art.png"
        if art_path.exists():
            ab_c1, ab_c2 = st.columns([1.25, 1.0])
            with ab_c1:
                st.markdown(
                    """
                    <div class="section-card">
                    <b>FloodSense AI</b> is an educational Geo-Hazard Machine Learning and GIS platform built to estimate spatial
                    flood susceptibility across Indian districts using open-access historical flood inventories and
                    multi-source environmental datasets.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with ab_c2:
                st.image(
                    str(art_path),
                    caption="Multi-Source Satellite & Environmental GIS-to-ML Architecture",
                    width="stretch",
                )
        else:
            st.markdown(
                """
                <div class="section-card">
                <b>FloodSense AI</b> is an educational Geo-Hazard Machine Learning and GIS platform built to estimate spatial
                flood susceptibility across Indian districts using open-access historical flood inventories and
                multi-source environmental datasets.
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown(
            """
            ### 1. Documented Dataset Sources
            - **India Flood Inventory (IFI v3 & IFI-Impacts):** HydroSense Lab, IIT Delhi & India Meteorological Department (CC BY 4.0 / CC BY-NC 4.0). Provides 6,876 historical IMD flood events (1967–2023), satellite-derived flooded area (`Corrected_Percent_Flooded_Area`), and District Flood Severity Index (`DFSI`).
            - **INDOFLOODS:** HydroSense Lab, IIT Delhi & Central Water Commission (CC BY 4.0). Used as an independent external validation set of 155 Open CWC river gauge stations with documented flood exceedances (59 Restricted gauges are explicitly excluded to prevent false-negative bias).
            - **Copernicus DEM GLO-30 (AWS Open Data):** 30 m Digital Elevation Model used to extract elevation and 3×3 Horn terrain slope.
            - **NASA POWER (`PRECTOTCORR`):** 0.5° × 0.625° MERRA-2 precipitation climatology and near-real-time daily rainfall.
            - **ESA WorldCover 10m v200 (CC BY 4.0):** Global 10 m land-use / land-cover classification.
            - **geoBoundaries ADM1/ADM2 (CC BY 4.0) & Natural Earth 10m Rivers (CC0):** Administrative boundaries (`EPSG:4326`) and river centerlines (`EPSG:7755` for metric distances).
            - **GeoNames India (`IN.zip`, CC BY 4.0) & Open-Meteo / GloFAS API:** `4,288` village/town locations across `716` districts and live 7-day precipitation & river discharge on map click.

            ### 2. Methodology & Spatial Leakage Prevention
            - Each district is represented by an interior point (`representative_point()`) labeled using satellite-observed inundation (`Corrected_Percent_Flooded_Area >= 1.0%`), giving every location an empirical observation basis.
            - All six models (**Logistic Regression**, **Decision Tree**, **Random Forest**, **XGBoost**, **SVM**, and **KNN**) are evaluated using **5-Fold StratifiedGroupKFold grouped by State/UT** and a held-out unseen-state test block to prevent geographical data leakage.
            - Class imbalance is handled via balanced class weights (`class_weight='balanced'` / `scale_pos_weight`).

            ### 3. Known Model & Spatial Limitations
            1. **Not an Operational Warning System:** Susceptibility probabilities reflect long-term spatial patterns, not real-time flood forecasts, timing, or inundation depth.
            2. **District Representative Sampling:** Point terrain and land-cover features at a district's representative point may not capture intra-district micro-topography in large or mountainous districts.
            3. **Resolution & Temporal Mismatch:** Datasets span differing resolutions (10 m WorldCover, 30 m Copernicus DEM, ~50 km NASA POWER) and periods (1967–2023).
            4. **Probability Calibration:** Raw classifier probabilities require calibration assessment (shown in the Reliability Diagram) before being interpreted as physical probabilities.

            ### 4. Responsible AI Usage
            AI tools were used strictly as development assistants for architecture design, GIS/ML debugging, and documentation review. All code, dataset alignments, spatial joins, and evaluation metrics were independently executed and verified against primary sources (see `AI_USAGE.md`).
            """
        )

    # =========================================================================
    # SECTION 7: SIX-MODEL EVALUATION LABORATORY
    # =========================================================================
    elif section == "7. Six-Model Lab":
        st.subheader("Six-Model Evaluation Laboratory (9-Step Workflow)")
        st.caption(
            "1) Upload CSV → 2) Preview & Validate → 3) Target Column → 4) Input Features → "
            "5) Train/Test Split → 6) Choose Algorithms → 7) Train & Compare → "
            "8) Pre-Trained FloodSense Models → 9) Export CSV/PDF Reports."
        )

        # Step 1: Upload CSV Dataset (or load built-in / download sample template)
        st.markdown("#### Step 1 · Upload Dataset or Load Built-In Benchmark")
        src_col1, src_col2, src_col3, src_col4 = st.columns([1.8, 1.0, 1.05, 0.95])
        with src_col1:
            uploaded_file = st.file_uploader("Upload your own CSV dataset", type=["csv"])
        with src_col2:
            st.markdown("<div style='height:1.65rem;'></div>", unsafe_allow_html=True)
            use_builtin_districts = st.button("Load Districts Dataset (717)", use_container_width=True)
        with src_col3:
            st.markdown("<div style='height:1.65rem;'></div>", unsafe_allow_html=True)
            use_builtin_events = st.button("Load INDOFLOODS Events (4,548)", use_container_width=True)
        with src_col4:
            st.markdown("<div style='height:1.65rem;'></div>", unsafe_allow_html=True)
            template_cols = FEATURE_COLUMNS + ["flood_label", "state_name"]
            template_df = preds[[c for c in template_cols if c in preds.columns]].head(50)
            st.download_button(
                "Sample CSV Template",
                data=template_df.to_csv(index=False).encode("utf-8"),
                file_name="floodsense_sample_upload.csv",
                mime="text/csv",
                use_container_width=True,
                help="Download a compatible 50-row FloodSense CSV to test custom upload & pre-trained evaluation.",
            )

        if use_builtin_districts:
            builtin_path = PROCESSED_DIR / "flood_dataset.csv"
            st.session_state["lab_df"] = pd.read_csv(builtin_path)
            st.session_state["lab_dataset_label"] = "flood_dataset.csv (Built-In 717 Districts)"
            st.session_state.pop("lab_result", None)
        elif use_builtin_events:
            events_path = PROCESSED_DIR / "indofloods_events_dataset.csv"
            if events_path.exists():
                st.session_state["lab_df"] = pd.read_csv(events_path)
                st.session_state["lab_dataset_label"] = "indofloods_events_dataset.csv (Built-In 4,548 CWC Events)"
                st.session_state.pop("lab_result", None)
            else:
                st.error("INDOFLOODS events dataset not found. Run `python -m src.run_pipeline` first.")
        elif uploaded_file is not None:
            upload_sig = (uploaded_file.name, uploaded_file.size)
            if st.session_state.get("last_upload_sig") != upload_sig:
                try:
                    uploaded_df = pd.read_csv(uploaded_file)
                    st.session_state["lab_df"] = uploaded_df
                    st.session_state["lab_dataset_label"] = uploaded_file.name
                    st.session_state["last_upload_sig"] = upload_sig
                    st.session_state.pop("lab_result", None)
                except Exception as exc:
                    st.error(f"Could not read CSV file: {exc}")

        lab_df = st.session_state.get("lab_df")
        dataset_label = st.session_state.get("lab_dataset_label", "Uploaded CSV")

        if lab_df is None:
            st.info(
                "Upload a CSV dataset above, download the **Sample CSV Template**, or load one of the two built-in datasets "
                "(**717 Districts** or **4,548 INDOFLOODS CWC Events**)."
            )
            return

        # Step 2: Preview Uploaded Data
        st.markdown(f"#### Step 2 · Preview Uploaded Data — `{dataset_label}` ({lab_df.shape[0]} rows × {lab_df.shape[1]} columns)")
        with st.expander("Data Preview, Schema & Missing-Value Audit", expanded=True):
            p_tab1, p_tab2, p_tab3 = st.tabs(["Sample Rows (Head 15)", "Column Schema & Missing Audit", "Summary Statistics"])
            with p_tab1:
                st.dataframe(lab_df.head(15), width="stretch")
            with p_tab2:
                miss_counts = lab_df.isna().sum()
                miss_df = pd.DataFrame(
                    {
                        "Column": lab_df.columns,
                        "Dtype": [str(t) for t in lab_df.dtypes],
                        "Missing": [int(miss_counts[c]) for c in lab_df.columns],
                        "Unique": [int(lab_df[c].nunique(dropna=True)) for c in lab_df.columns],
                    }
                )
                st.dataframe(miss_df, width="stretch", height=230, hide_index=True)
            with p_tab3:
                st.dataframe(lab_df.describe(include="all").T.astype(str), width="stretch", height=230)

        # Steps 3 & 4: Target Column & Input Features
        st.markdown("#### Steps 3 & 4 · Select Target Column & Input Features")
        all_cols = lab_df.columns.tolist()
        if "flood_label" in all_cols:
            default_target = "flood_label"
        elif "severe_flood_label" in all_cols:
            default_target = "severe_flood_label"
        else:
            default_target = all_cols[-1]
        cfg1, cfg2, cfg3 = st.columns(3)
        target_col = cfg1.selectbox("Step 3: Target Column", options=all_cols, index=all_cols.index(default_target))

        candidate_features = [c for c in all_cols if c != target_col]
        group_options = ["None (Standard Split)"] + [c for c in candidate_features if lab_df[c].nunique() >= 3]
        preferred_groups = ["spatial_block", "gauge_id", "state_name", "macro_region", "district_name"]
        default_grp = next((g for g in preferred_groups if g in group_options), "None (Standard Split)")
        group_choice = cfg3.selectbox(
            "Group / Spatial Block Column (optional)",
            options=group_options,
            index=group_options.index(default_grp),
            help="Prevents geographical/group data leakage across identical test splits.",
        )
        group_col = None if group_choice.startswith("None") else group_choice

        indo_event_exclude = {"event_id", "gauge_id", "state_name", "basin"}
        if set(FEATURE_COLUMNS).issubset(candidate_features) and "severe_flood_label" not in all_cols:
            default_feats = [c for c in FEATURE_COLUMNS if c in candidate_features]
        elif "severe_flood_label" in all_cols:
            default_feats = [c for c in candidate_features if c not in indo_event_exclude]
        else:
            default_feats = [
                c
                for c in candidate_features
                if c != group_col
                and c.lower() != "id"
                and not c.lower().endswith("_id")
                and (
                    pd.api.types.is_numeric_dtype(lab_df[c])
                    or lab_df[c].nunique(dropna=True) <= 40
                )
            ]
        selected_features = cfg2.multiselect(
            "Step 4: Input Feature Columns",
            options=candidate_features,
            default=default_feats,
        )

        # Validate uploaded dataset live
        val_report = validate_uploaded_dataframe(lab_df, target_col, selected_features)
        for err in val_report.errors:
            st.error(err)
        for warn in val_report.warnings:
            st.warning(warn)

        if val_report.is_valid:
            c_info = ", ".join(f"{k}: {v}" for k, v in val_report.class_counts.items())
            st.success(
                f"Validation Passed — {val_report.n_rows_clean} valid rows | {val_report.n_classes} classes ({c_info}) | "
                f"{len(val_report.numeric_features)} numeric & {len(val_report.categorical_features)} categorical features."
            )

        # Steps 5, 6 & 8: Configure Train/Test Split, Choose Algorithms & Pre-Trained Evaluation
        st.markdown("#### Steps 5, 6 & 8 · Configure Split, Choose Algorithms & Pre-Trained Models")
        m_col, s_col = st.columns([1.6, 1.0])
        with m_col:
            selected_models = st.multiselect(
                "Step 6: Choose 2 to 6 ML Algorithms to Train & Compare",
                options=LAB_MODELS,
                default=LAB_MODELS,
            )
        with s_col:
            test_size = st.slider("Step 5: Test Split Size", min_value=0.15, max_value=0.45, value=0.25, step=0.05)
            sc_a, sc_b = st.columns(2)
            stratify = sc_a.checkbox("Stratify Split", value=True)
            random_state = int(sc_b.number_input("Random Seed", min_value=0, max_value=9999, value=42, step=1))

        compat_pretrained = check_pretrained_compatibility(
            lab_df.columns.tolist(),
            list(val_report.class_counts.keys()),
        )
        is_builtin_training_corpus = dataset_label.startswith("flood_dataset.csv")
        include_pretrained = st.checkbox(
            "Step 8: Evaluate compatible pre-trained FloodSense models (Logistic Regression, Decision Tree, Random Forest, XGBoost, SVM, KNN)",
            value=(compat_pretrained and not is_builtin_training_corpus),
            disabled=not compat_pretrained,
            help=(
                "Evaluates the saved FloodSense .joblib artifacts on the identical test split. "
                "Disabled by default for built-in flood_dataset.csv to prevent in-sample overlap; enable for new custom CSV uploads."
            ),
        )
        if include_pretrained and is_builtin_training_corpus:
            st.warning(
                "Pre-trained FloodSense artifacts were originally trained on all 717 districts of `flood_dataset.csv`, "
                "so their metrics here include in-sample overlap (~0.99). The Best Generalizing Model recommendation "
                "strictly ranks the live-trained models on the unseen test split."
            )

        run_disabled = (not val_report.is_valid) or (len(selected_models) < 2)
        if len(selected_models) < 2:
            st.warning("Select at least 2 models to run a comparison.")

        # Step 7: Train & Compare Models
        if st.button("Step 7 · Train & Compare Selected Models", type="primary", disabled=run_disabled):
            with st.spinner("Training & evaluating selected models on identical test split..."):
                lab_res = run_six_model_comparison(
                    df=lab_df,
                    target_col=target_col,
                    selected_features=selected_features,
                    selected_models=selected_models,
                    test_size=test_size,
                    stratify=stratify,
                    group_col=group_col,
                    include_pretrained=include_pretrained,
                    random_state=random_state,
                )
            st.session_state["lab_result"] = lab_res
            st.session_state["lab_result_dataset"] = dataset_label

        lab_res = st.session_state.get("lab_result")
        if lab_res is not None:
            st.markdown("---")
            rec = lab_res["recommendation"]
            st.markdown(
                render_kpi_card(
                    f"Best Generalizing Model • {lab_res['split_method']} (Train={lab_res['train_size']}, Test={lab_res['test_size']})",
                    rec["best_model"],
                    f"Test F1: {rec['test_f1']:.4f} | Test Recall: {rec['test_recall']:.4f} | Test Acc: {rec['test_accuracy']:.4f} | ROC-AUC: {rec['test_roc_auc']}",
                    "#22C55E",
                    "rgba(34, 197, 94, 0.2)",
                ),
                unsafe_allow_html=True,
            )
            st.info(rec["rationale"])
            if rec["overfit_warnings"]:
                st.warning(
                    "Overfitting detected (Train Accuracy − Test Accuracy > 0.12) in: "
                    + ", ".join(rec["overfit_warnings"])
                    + ". High training accuracy does not indicate reliable generalization."
                )

            summary_df = lab_res["summary_df"]
            st.subheader("Model Performance & Latency Comparison")
            st.dataframe(
                summary_df.style.highlight_max(
                    subset=["Test Accuracy", "Precision", "Recall", "F1-Score"],
                    color="#DCFCE7",
                ),
                width="stretch",
                hide_index=True,
            )

            ch1, ch2 = st.columns(2)
            with ch1:
                melt_lab = summary_df.melt(
                    id_vars="Model",
                    value_vars=["Test Accuracy", "Precision", "Recall", "F1-Score"],
                    var_name="Metric",
                    value_name="Score",
                )
                fig_lab_bar = px.bar(
                    melt_lab,
                    x="Metric",
                    y="Score",
                    color="Model",
                    barmode="group",
                    range_y=[0, 1.05],
                    title="Held-Out Test Metrics Across Evaluated Models",
                )
                st.plotly_chart(style_plotly(fig_lab_bar), width="stretch")

            with ch2:
                roc_curves = lab_res["roc_curves"]
                if roc_curves:
                    fig_roc = go.Figure()
                    fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random Baseline", line=dict(dash="dash", color="#94A3B8")))
                    for m_name, rc in roc_curves.items():
                        fig_roc.add_trace(go.Scatter(x=rc["fpr"], y=rc["tpr"], mode="lines", name=f"{m_name} (AUC={rc['auc']:.3f})"))
                    fig_roc.update_layout(
                        title="ROC Curves (Held-Out Test Split)",
                        xaxis_title="False Positive Rate",
                        yaxis_title="True Positive Rate",
                    )
                    st.plotly_chart(style_plotly(fig_roc), width="stretch")
                else:
                    fig_lat = px.bar(
                        summary_df,
                        x="Model",
                        y="Pred Time (ms)",
                        color="Train Time (s)",
                        title="Prediction Latency (ms) & Training Time (s)",
                    )
                    st.plotly_chart(style_plotly(fig_lat), width="stretch")

            st.subheader("Confusion Matrices (Held-Out Test Set)")
            cms = lab_res["confusion_matrices"]
            class_names = lab_res["class_names"]
            cm_items = list(cms.items())
            for start in range(0, len(cm_items), 3):
                batch = cm_items[start : start + 3]
                cols = st.columns(len(batch))
                for c_idx, (m_name, cm_list) in enumerate(batch):
                    fig_cm = px.imshow(
                        np.array(cm_list),
                        text_auto=True,
                        x=[f"Pred {c}" for c in class_names],
                        y=[f"True {c}" for c in class_names],
                        color_continuous_scale="Teal",
                        title=m_name,
                    )
                    fig_cm.update_layout(coloraxis_showscale=False, height=290)
                    cols[c_idx].plotly_chart(style_plotly(fig_cm), width="stretch")

            feat_imps = lab_res["feature_importances"]
            if feat_imps:
                st.subheader("Feature Importance Explorer")
                fi_model = st.selectbox("Select Model for Feature Importance", options=list(feat_imps.keys()))
                fi_df = pd.DataFrame(feat_imps[fi_model])
                if not fi_df.empty:
                    fig_fi = px.bar(
                        fi_df,
                        x="importance",
                        y="feature",
                        orientation="h",
                        color="importance",
                        color_continuous_scale=["#0284C7", "#38BDF8", "#7DD3FC"],
                        title=f"Top Features — {fi_model}",
                    )
                    fig_fi.update_layout(yaxis={"categoryorder": "total ascending"}, coloraxis_showscale=False)
                    st.plotly_chart(style_plotly(fig_fi), width="stretch")

            st.markdown("#### Step 9 · Export Reports & Test Predictions")
            exp1, exp2, exp3 = st.columns(3)
            exp1.download_button(
                "Download Comparison Metrics (CSV)",
                data=summary_df.to_csv(index=False).encode("utf-8"),
                file_name="six_model_comparison.csv",
                mime="text/csv",
                use_container_width=True,
            )
            exp2.download_button(
                "Download Test Predictions (CSV)",
                data=lab_res["predictions_df"].to_csv(index=False).encode("utf-8"),
                file_name="six_model_test_predictions.csv",
                mime="text/csv",
                use_container_width=True,
            )
            pdf_bytes = generate_comparison_pdf_bytes(lab_res, dataset_label=st.session_state.get("lab_result_dataset", "Uploaded CSV"))
            exp3.download_button(
                "Download Full Evaluation Report (PDF)",
                data=pdf_bytes,
                file_name="floodsense_six_model_report.pdf",
                mime="application/pdf",
                use_container_width=True,
            )

    # =========================================================================
    # SECTION 8: DATA PROCESSING & EDA
    # =========================================================================
    elif section == "8. Data Processing & EDA":
        st.subheader("Data Processing Pipeline & Exploratory Data Analysis")
        st.caption(
            "End-to-end data quality audit, missing-value verification, duplicate/coordinate validation, "
            "IQR outlier analysis, statistical summaries, and class balance for the 717-district FloodSense dataset."
        )
        art_path = ASSETS_DIR / "gis_pipeline_art.png"
        if art_path.exists():
            with st.expander("View GIS & Environmental Data Integration Architecture Illustration", expanded=False):
                st.image(str(art_path), caption="Copernicus DEM + NASA POWER + Natural Earth Rivers → GIS & ML Susceptibility Pipeline", width="stretch")

        audit = data.get("audit", {})
        a1, a2, a3, a4 = st.columns(4)
        a1.markdown(
            render_kpi_card("Matched & Clean Districts", f"{len(preds):,}", f"From {audit.get('total_geo_districts', 735)} ADM2 polygons", "#38BDF8", "rgba(56,189,248,0.16)"),
            unsafe_allow_html=True,
        )
        a2.markdown(
            render_kpi_card("Duplicates / Invalid Removed", f"{audit.get('duplicates_or_invalid_removed', 0)}", "CRS EPSG:4326 bounds verified", "#22C55E", "rgba(34,197,94,0.16)"),
            unsafe_allow_html=True,
        )
        total_missing_after = sum(audit.get("missing_after_imputation", {}).values()) if audit else int(preds[FEATURE_COLUMNS].isna().sum().sum())
        a3.markdown(
            render_kpi_card("Missing Features (Final)", f"{total_missing_after}", "Pipeline SimpleImputer verified", "#22C55E", "rgba(34,197,94,0.16)"),
            unsafe_allow_html=True,
        )
        a4.markdown(
            render_kpi_card("INDOFLOODS External Gauges", f"{audit.get('indofloods_open_gauges', 155)}", f"{audit.get('indofloods_restricted_excluded', 59)} Restricted excluded", "#F59E0B", "rgba(245,158,11,0.16)"),
            unsafe_allow_html=True,
        )

        eda_col1, eda_col2 = st.columns([1.0, 1.35])
        with eda_col1:
            lbl_counts = preds["flood_label"].value_counts().sort_index()
            lbl_df = pd.DataFrame(
                {
                    "Class": ["0 — Observed Low/Non-Inundated (<1.0% flooded)", "1 — Observed Flooded (>=1.0% flooded)"],
                    "Count": [int(lbl_counts.get(0, 0)), int(lbl_counts.get(1, 0))],
                    "LabelColor": ["Low", "High"],
                }
            )
            fig_lbl = px.bar(
                lbl_df,
                x="Class",
                y="Count",
                color="LabelColor",
                color_discrete_map=UI_RISK_COLORS,
                text="Count",
                title="Target Variable Distribution (Satellite-Observed Ground Truth)",
            )
            fig_lbl.update_layout(showlegend=False)
            st.plotly_chart(style_plotly(fig_lbl), width="stretch")

        with eda_col2:
            st.markdown("**Feature Schema, Data Types & Missing-Value Audit**")
            core_cols = FEATURE_COLUMNS + ["flood_label", "corrected_percent_flooded_area", "imd_events", "state_name"]
            avail_core = [c for c in core_cols if c in preds.columns]
            schema_audit = pd.DataFrame(
                {
                    "Column": avail_core,
                    "Data Type": [str(preds[c].dtype) for c in avail_core],
                    "Missing (Before)": [audit.get("missing_before_imputation", {}).get(c, 0) for c in avail_core],
                    "Missing (After)": [int(preds[c].isna().sum()) for c in avail_core],
                    "Unique Values": [int(preds[c].nunique(dropna=True)) for c in avail_core],
                }
            )
            st.dataframe(schema_audit, width="stretch", height=320, hide_index=True)

        tab_stat, tab_iqr, tab_raw = st.tabs(["Statistical Summary (describe)", "IQR Outlier Inspection", "Processed Dataset Explorer"])
        with tab_stat:
            num_summary_cols = [
                "latitude",
                "longitude",
                "elevation_m",
                "slope_deg",
                "rainfall_mm",
                "monsoon_rainfall_mm",
                "river_distance_km",
                "corrected_percent_flooded_area",
                "imd_events",
            ]
            avail_num = [c for c in num_summary_cols if c in preds.columns]
            st.dataframe(preds[avail_num].describe().T.round(3), width="stretch")

        with tab_iqr:
            st.caption("Statistical IQR outliers reflect genuine Himalayan elevation and monsoon rainfall extremes and are intentionally retained.")
            iqr_rows = []
            for col in ["elevation_m", "slope_deg", "rainfall_mm", "river_distance_km"]:
                q1 = float(preds[col].quantile(0.25))
                q3 = float(preds[col].quantile(0.75))
                iqr = q3 - q1
                low_b, high_b = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                n_out = int(((preds[col] < low_b) | (preds[col] > high_b)).sum())
                iqr_rows.append(
                    {
                        "Feature": col,
                        "Q1": round(q1, 2),
                        "Median": round(float(preds[col].median()), 2),
                        "Q3": round(q3, 2),
                        "IQR": round(iqr, 2),
                        "Upper Fence (Q3 + 1.5*IQR)": round(high_b, 2),
                        "Outlier Count": n_out,
                        "Outlier Share (%)": round(100.0 * n_out / len(preds), 2),
                    }
                )
            st.dataframe(pd.DataFrame(iqr_rows), width="stretch", hide_index=True)

        with tab_raw:
            preview_cols = [
                "district_name",
                "state_name",
                "latitude",
                "longitude",
                "elevation_m",
                "slope_deg",
                "rainfall_mm",
                "river_distance_km",
                "land_cover",
                "flood_label",
                "corrected_percent_flooded_area",
                "imd_events",
            ]
            st.dataframe(preds[[c for c in preview_cols if c in preds.columns]].head(100), width="stretch", height=320)
            st.download_button(
                "Download Preprocessed FloodSense Dataset (CSV)",
                data=preds[[c for c in preview_cols if c in preds.columns]].to_csv(index=False).encode("utf-8"),
                file_name="floodsense_preprocessed_dataset.csv",
                mime="text/csv",
            )


if __name__ == "__main__":
    main()
