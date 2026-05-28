from __future__ import annotations

from datetime import timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import altair as alt
import pandas as pd
import streamlit as st

from notebooks.utils import simulate_duck_curve_bess
from notebooks.operational_prediction import (
    DASHBOARD_LATEST_FILENAME,
    FORECAST_SOURCE_ESIOS,
    FORECAST_SOURCE_OWN,
    FORECAST_SOURCE_RESIDUAL,
    generate_operational_prediction,
    load_latest_prediction_payload,
)

LATEST_JSON_HINT = "prediction_dashboard_latest.json"
PENINSULAR_TIMEZONE = ZoneInfo("Europe/Madrid")
FORECAST_SOURCE_KEYS = ("esios", "modelos_propios", "residual")
FORECAST_SOURCE_LABELS = {
    FORECAST_SOURCE_ESIOS: "ESIOS",
    FORECAST_SOURCE_OWN: "Mis modelos",
    FORECAST_SOURCE_RESIDUAL: "Residual",
}
MODEL_FAMILY_DISPLAY_SUFFIXES = (" + corrector AR residual",)
SERIES_COLORS = {
    "Demanda MW": "#31556f",
    "Renovable MW": "#2f8f83",
    "Demanda residual MW": "#b85c5c",
    "Cobertura bruta %": "#557a46",
    "PredicciÃ³n MW": "#2f6f9f",
    "Demanda residual base": "#b85c5c",
    "Demanda residual con BESS": "#31556f",
}
CHART_GRID_COLOR = "#dfe8ec"
CHART_GRID_OPACITY = 0.12
CHART_GRID_WIDTH = 0.25
CHART_LABEL_COLOR = "#536872"
CHART_TITLE_COLOR = "#425661"
CHART_TIME_AXIS_FORMAT = "%H:%M"
CHART_TIME_TOOLTIP_FORMAT = "%d %b %H:%M"
BESS_POWER_MW = 2000.0
BESS_ENERGY_MWH = 8000.0
BESS_ROUNDTRIP_EFFICIENCY = 0.90
BESS_CHARGE_HOURS = (12, 13, 14, 15)
BESS_DISCHARGE_HOURS = (19, 20, 21, 22)
BESS_TITLE = "Simulación BESS sobre la demanda residual"
BESS_CAPTION = (
    "Las ventanas de carga y descarga muestran cómo el almacenamiento desplaza energía del mediodía a la tarde-noche."
)


def configure_page() -> None:
    st.set_page_config(
        page_title="Predicción operativa de mañana",
        page_icon=":material/insights:",
        layout="wide",
    )


def build_app_styles() -> str:
    return """
<style>
    :root {
        --app-ink: #1f2f3a;
        --app-muted: #667985;
        --app-line: #d8e2e7;
        --app-panel: #ffffff;
        --app-accent: #2f6f9f;
    }

    .block-container {
        max-width: 1240px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    h1 {
        color: var(--app-ink);
        font-weight: 720;
        letter-spacing: 0;
        margin-bottom: 0.25rem;
    }

    h2, h3 {
        color: var(--app-ink);
        font-weight: 650;
        letter-spacing: 0;
        margin-top: 1.25rem;
    }

    [data-testid="stCaptionContainer"] {
        color: var(--app-muted);
    }

    [data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.92);
        border: 1px solid var(--app-line);
        border-radius: 8px;
        padding: 0.9rem 1rem;
        box-shadow: 0 8px 22px rgba(31, 47, 58, 0.06);
    }

    [data-testid="stMetricLabel"] {
        color: var(--app-muted);
        font-weight: 600;
    }

    [data-testid="stMetricValue"] {
        color: var(--app-ink);
        font-weight: 720;
    }

    div.stButton > button {
        border-radius: 8px;
        border: 1px solid #265f89;
        box-shadow: 0 8px 18px rgba(47, 111, 159, 0.16);
        font-weight: 650;
    }

    div.stButton > button:hover {
        border-color: #1f5279;
        box-shadow: 0 10px 24px rgba(47, 111, 159, 0.22);
    }

    [data-testid="stAlert"] {
        border-radius: 8px;
        border: 1px solid var(--app-line);
    }

    [data-testid="stHorizontalBlock"] {
        gap: 1rem;
    }
</style>
"""


def inject_app_styles() -> None:
    st.markdown(build_app_styles(), unsafe_allow_html=True)


def can_regenerate_prediction() -> bool:
    return (Path(__file__).resolve().parent / "data" / "tfg.db").exists()


def normalize_prediction_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    if "prediction_rows" in payload:
        return list(payload["prediction_rows"])

    if "predictions" not in payload:
        return []

    rows: list[dict[str, Any]] = []
    for row in payload["predictions"]:
        rows.append(
            {
                "Target": row["target"],
                "Strategy": row["strategy"],
                "ModelFamily": row["model_family"],
                "ModelSourceNotebook": row.get("model_source_notebook", ""),
                "TargetTimeUTC": row["target_time_utc"],
                "TargetTimePeninsular": row["target_time_peninsular"],
                "PredictedMW": row["predicted_mw"],
                "OfficialForecastMW": row.get("official_forecast_mw"),
                "OperationalSource": row.get("operational_source", ""),
                "ModelInferenceStatus": row.get("model_inference_status", ""),
                "DemandMW": row.get("demand_mw"),
                "SolarMW": row.get("solar_mw"),
                "WindMW": row.get("wind_mw"),
                "RenewableSupplyMW": row.get("renewable_supply_mw"),
                "CoveragePct": row.get("coverage_pct"),
                "CoveragePctCapped": row.get("coverage_pct_capped"),
            }
        )
    return rows


def display_model_family(row: pd.Series | dict[str, Any]) -> str:
    model_family = str(row.get("ModelFamily", ""))
    for suffix in MODEL_FAMILY_DISPLAY_SUFFIXES:
        if model_family.endswith(suffix):
            return model_family[: -len(suffix)]
    return model_family


def build_prediction_frame(payload: dict[str, Any]) -> pd.DataFrame:
    frame = pd.DataFrame(normalize_prediction_rows(payload))
    if frame.empty:
        return frame
    frame["TargetTimePeninsular"] = pd.to_datetime(frame["TargetTimePeninsular"])
    frame["PredictedMW"] = frame["PredictedMW"].astype(float)
    if "OfficialForecastMW" in frame:
        frame["OfficialForecastMW"] = pd.to_numeric(
            frame["OfficialForecastMW"],
            errors="coerce",
        )
    for column in [
        "DemandMW",
        "SolarMW",
        "WindMW",
        "RenewableSupplyMW",
        "CoveragePct",
        "CoveragePctCapped",
    ]:
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame.sort_values(["Target", "Strategy", "TargetTimePeninsular"]).reset_index(drop=True)


def extract_meta(payload: dict[str, Any]) -> dict[str, str]:
    return {
        "target_date": str(payload.get("target_date", "pendiente")),
        "generated_at_utc": str(payload.get("generated_at_utc", "pendiente")),
        "schema_version": str(payload.get("schema_version", "prediction_dashboard_v1")),
        "forecast_source": str(payload.get("forecast_source", FORECAST_SOURCE_ESIOS)),
    }


def format_generated_at_peninsular(generated_at_utc: str) -> str:
    try:
        generated_at = pd.Timestamp(generated_at_utc)
    except (TypeError, ValueError):
        return generated_at_utc
    if pd.isna(generated_at):
        return generated_at_utc
    if generated_at.tzinfo is None:
        generated_at = generated_at.tz_localize(timezone.utc)
    generated_at_peninsular = generated_at.tz_convert(PENINSULAR_TIMEZONE)
    return f"{generated_at_peninsular:%d/%m/%Y %H:%M} (Europe/Madrid)"


def normalize_daily_summary_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    if "daily_summary_rows" in payload:
        return list(payload["daily_summary_rows"])

    rows = payload.get("daily_summary", [])
    normalized: list[dict[str, Any]] = []
    for row in rows:
        normalized.append(
            {
                "Strategy": row["strategy"],
                "NetLoadMeanMW": row["net_load_mean_mw"],
                "NetLoadMinMW": row["net_load_min_mw"],
                "NetLoadMaxMW": row["net_load_max_mw"],
                "RenewableSupplyMeanMW": row["renewable_supply_mean_mw"],
                "CoverageMeanPct": row["coverage_mean_pct"],
                "CoverageMaxPct": row["coverage_max_pct"],
                "CoverageCappedMeanPct": row["coverage_capped_mean_pct"],
                "HoursCoverageAbove50": row["hours_coverage_above_50"],
                "HoursCoverageAbove80": row["hours_coverage_above_80"],
                "HoursCoverageAbove100": row["hours_coverage_above_100"],
                "HoursNetLoadBelowZero": row["hours_net_load_below_zero"],
                "PeakNetLoadHourPeninsular": row["peak_net_load_hour_peninsular"],
            }
        )
    return normalized


def build_daily_summary_frame(payload: dict[str, Any]) -> pd.DataFrame:
    frame = pd.DataFrame(normalize_daily_summary_rows(payload))
    if frame.empty:
        return frame
    numeric_columns = [
        "NetLoadMeanMW",
        "NetLoadMinMW",
        "NetLoadMaxMW",
        "RenewableSupplyMeanMW",
        "CoverageMeanPct",
        "CoverageMaxPct",
        "CoverageCappedMeanPct",
        "HoursCoverageAbove50",
        "HoursCoverageAbove80",
        "HoursCoverageAbove100",
        "HoursNetLoadBelowZero",
    ]
    for column in numeric_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame.sort_values("Strategy").reset_index(drop=True)


def build_strategy_overview_frame(
    frame: pd.DataFrame,
    strategy: str,
) -> pd.DataFrame:
    strategy_frame = frame[frame["Strategy"] == strategy].copy()
    if strategy_frame.empty:
        return pd.DataFrame()

    pivot_frame = (
        strategy_frame.pivot_table(
            index="TargetTimePeninsular",
            columns="Target",
            values="PredictedMW",
            aggfunc="first",
        )
        .reset_index()
        .rename_axis(None, axis=1)
        .sort_values("TargetTimePeninsular")
        .reset_index(drop=True)
    )
    if {"solar", "eolica"}.issubset(pivot_frame.columns):
        pivot_frame["renewable_supply"] = pivot_frame["solar"] + pivot_frame["eolica"]
    if {"demanda", "renewable_supply"}.issubset(pivot_frame.columns):
        pivot_frame["coverage_pct"] = (
            100.0 * pivot_frame["renewable_supply"] / pivot_frame["demanda"]
        )
        pivot_frame["coverage_pct"] = pivot_frame["coverage_pct"].fillna(0.0)
        pivot_frame["coverage_pct_capped"] = pivot_frame["coverage_pct"].clip(upper=100.0)
    if {"demanda", "renewable_supply"}.issubset(pivot_frame.columns) and "net_load" not in pivot_frame:
        pivot_frame["net_load"] = pivot_frame["demanda"] - pivot_frame["renewable_supply"]
    return pivot_frame


def resolve_strategy_selection(
    frame: pd.DataFrame,
    *,
    selected_strategy: str | None,
) -> tuple[list[str], str, pd.DataFrame]:
    available_strategies = sorted(frame["Strategy"].dropna().unique().tolist())
    if not available_strategies:
        return [], "", frame.iloc[0:0].copy()

    resolved_strategy = (
        selected_strategy if selected_strategy in available_strategies else available_strategies[0]
    )
    strategy_frame = frame[frame["Strategy"] == resolved_strategy].copy()
    return available_strategies, resolved_strategy, strategy_frame


def resolve_target_selection(
    frame: pd.DataFrame,
    *,
    strategy: str,
    selected_target: str | None,
) -> tuple[list[str], str, pd.DataFrame]:
    strategy_frame = frame[frame["Strategy"] == strategy].copy()
    available_targets = sorted(strategy_frame["Target"].dropna().unique().tolist())
    if not available_targets:
        return [], "", strategy_frame.iloc[0:0].copy()

    resolved_target = selected_target if selected_target in available_targets else available_targets[0]
    target_frame = strategy_frame[strategy_frame["Target"] == resolved_target].copy()
    return available_targets, resolved_target, target_frame


def resolve_forecast_source_selection(
    *,
    selected_source: str | None,
    previous_source: str | None,
) -> str:
    if selected_source in FORECAST_SOURCE_LABELS:
        return selected_source
    if previous_source in FORECAST_SOURCE_LABELS:
        return previous_source
    return FORECAST_SOURCE_ESIOS


def resolve_initial_forecast_source(payload: dict[str, Any] | None) -> str:
    if payload is None:
        return FORECAST_SOURCE_ESIOS

    payload_source = str(payload.get("forecast_source", FORECAST_SOURCE_ESIOS))
    if payload_source in FORECAST_SOURCE_LABELS:
        return payload_source
    return FORECAST_SOURCE_ESIOS


def payload_matches_selected_forecast_source(
    payload: dict[str, Any] | None,
    selected_source: str,
) -> bool:
    if payload is None:
        return True
    return resolve_initial_forecast_source(payload) == selected_source


def render_empty_state() -> None:
    st.info(
        f"No hay una predicción previa cargada. Pulsa el botón para generar una nueva o crea primero `{LATEST_JSON_HINT}`."
    )


def render_target_context(target_frame: pd.DataFrame, *, forecast_source: str) -> None:
    first_row = target_frame.iloc[0]
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Modelo", display_model_family(first_row))
    with col2:
        st.metric("Estrategia", str(first_row["Strategy"]))
    if forecast_source == FORECAST_SOURCE_RESIDUAL:
        st.caption(
            "La serie seleccionada corrige la predicción oficial de ESIOS con el modelo residual."
        )
    elif forecast_source == FORECAST_SOURCE_OWN:
        st.caption(
            "La serie seleccionada usa la ruta ganadora de tus modelos y, cuando aplica, el corrector residual."
        )
    else:
        st.caption(
            "La serie seleccionada usa la predicción oficial de ESIOS y alimenta las métricas derivadas."
        )


def render_daily_summary(summary_frame: pd.DataFrame, strategy: str) -> None:
    if summary_frame.empty:
        return

    strategy_summary = summary_frame[summary_frame["Strategy"] == strategy]
    if strategy_summary.empty:
        return

    row = strategy_summary.iloc[0]
    metric_cols = st.columns(3)
    metric_cols[0].metric("Cobertura media", f"{row['CoverageCappedMeanPct']:.1f}%")
    metric_cols[1].metric("Cobertura máxima", f"{row['CoverageMaxPct']:.1f}%")
    metric_cols[2].metric("Horas > 80%", int(row["HoursCoverageAbove80"]))

    secondary_cols = st.columns(4)
    secondary_cols[0].metric("Horas > 50%", int(row["HoursCoverageAbove50"]))
    secondary_cols[1].metric("Horas > 100%", int(row["HoursCoverageAbove100"]))
    secondary_cols[2].metric("Horas demanda residual < 0", int(row["HoursNetLoadBelowZero"]))
    secondary_cols[3].metric("Hora pico demanda residual", str(row["PeakNetLoadHourPeninsular"])[11:16])


def build_bess_simulation_frame(overview_frame: pd.DataFrame) -> pd.DataFrame:
    if overview_frame.empty or "net_load" not in overview_frame.columns:
        return pd.DataFrame()

    bess_input = overview_frame[["TargetTimePeninsular", "net_load"]].copy()
    bess_input["TargetTimePeninsular"] = pd.to_datetime(bess_input["TargetTimePeninsular"])
    bess_input["date_peninsular"] = bess_input["TargetTimePeninsular"].dt.date
    bess_input["hour_local"] = bess_input["TargetTimePeninsular"].dt.hour
    bess_input["net_load_mw"] = pd.to_numeric(bess_input["net_load"], errors="coerce")
    bess_input = bess_input.dropna(subset=["net_load_mw"]).reset_index(drop=True)
    if bess_input.empty:
        return pd.DataFrame()

    return simulate_duck_curve_bess(
        bess_input,
        power_mw=BESS_POWER_MW,
        energy_mwh=BESS_ENERGY_MWH,
        roundtrip_efficiency=BESS_ROUNDTRIP_EFFICIENCY,
        charge_hours=BESS_CHARGE_HOURS,
        discharge_hours=BESS_DISCHARGE_HOURS,
    )


def build_bess_window_frame(chart_frame: pd.DataFrame) -> pd.DataFrame:
    if chart_frame.empty:
        return pd.DataFrame(columns=["Inicio", "Fin", "Operacion"])

    local_dates = pd.to_datetime(chart_frame["Hora peninsular"]).dt.normalize().drop_duplicates()
    windows = []
    point_padding = pd.Timedelta(minutes=30)
    for local_date in local_dates:
        windows.extend(
            [
                {
                    "Inicio": local_date
                    + pd.Timedelta(hours=min(BESS_CHARGE_HOURS))
                    - point_padding,
                    "Fin": local_date
                    + pd.Timedelta(hours=max(BESS_CHARGE_HOURS))
                    + point_padding,
                    "Operacion": "Carga BESS",
                },
                {
                    "Inicio": local_date
                    + pd.Timedelta(hours=min(BESS_DISCHARGE_HOURS))
                    - point_padding,
                    "Fin": local_date
                    + pd.Timedelta(hours=max(BESS_DISCHARGE_HOURS))
                    + point_padding,
                    "Operacion": "Descarga BESS",
                },
            ]
        )
    return pd.DataFrame(windows)


def style_chart_axis(chart: alt.Chart) -> alt.Chart:
    return (
        chart.configure_axis(
            gridColor=CHART_GRID_COLOR,
            gridOpacity=CHART_GRID_OPACITY,
            gridWidth=CHART_GRID_WIDTH,
            labelColor=CHART_LABEL_COLOR,
            titleColor=CHART_TITLE_COLOR,
        )
        .configure_view(strokeWidth=0)
    )


def render_bess_simulation(bess_frame: pd.DataFrame) -> None:
    if bess_frame.empty:
        return

    st.subheader(BESS_TITLE)
    st.caption(BESS_CAPTION)
    chart_frame = bess_frame[
        [
            "TargetTimePeninsular",
            "net_load_mw",
            "net_load_bess_mw",
        ]
    ].copy()
    chart_frame = chart_frame.rename(
        columns={
            "TargetTimePeninsular": "Hora peninsular",
            "net_load_mw": "Demanda residual base",
            "net_load_bess_mw": "Demanda residual con BESS",
        }
    )
    line_frame = chart_frame.melt(
        id_vars=["Hora peninsular"],
        value_vars=["Demanda residual base", "Demanda residual con BESS"],
        var_name="Serie",
        value_name="MW",
    )
    window_frame = build_bess_window_frame(chart_frame)
    window_chart = (
        alt.Chart(window_frame)
        .mark_rect(opacity=0.18)
        .encode(
            x=alt.X("Inicio:T", title="Hora peninsular", axis=alt.Axis(format=CHART_TIME_AXIS_FORMAT)),
            x2=alt.X2("Fin:T"),
            color=alt.Color(
                "Operacion:N",
                title="",
                scale=alt.Scale(
                    domain=["Carga BESS", "Descarga BESS"],
                    range=["#2ca25f", "#de2d26"],
                ),
            ),
            tooltip=[
                alt.Tooltip("Inicio:T", title="Inicio", format=CHART_TIME_TOOLTIP_FORMAT),
                alt.Tooltip("Fin:T", title="Fin", format=CHART_TIME_TOOLTIP_FORMAT),
                alt.Tooltip("Operacion:N", title="Operacion"),
            ],
        )
    )
    line_chart = (
        alt.Chart(line_frame)
        .mark_line(point={"filled": True, "size": 42}, strokeWidth=2.6)
        .encode(
            x=alt.X(
                "Hora peninsular:T",
                title="Hora peninsular",
                axis=alt.Axis(format=CHART_TIME_AXIS_FORMAT),
            ),
            y=alt.Y("MW:Q", title="MW"),
            color=alt.Color("Serie:N", title=""),
            tooltip=["Hora peninsular:T", "Serie:N", alt.Tooltip("MW:Q", format=".0f")],
        )
    )
    bess_chart = style_chart_axis((window_chart + line_chart).resolve_scale(color="independent"))
    st.altair_chart(bess_chart.properties(height=320), width="stretch")


def build_multi_series_area_chart(
    chart_frame: pd.DataFrame,
    *,
    x_column: str,
    value_columns: list[str],
    height: int,
) -> alt.Chart:
    long_frame = chart_frame.melt(
        id_vars=[x_column],
        value_vars=value_columns,
        var_name="Serie",
        value_name="MW",
    )
    return style_chart_axis(
        alt.Chart(long_frame)
        .mark_area(opacity=0.55)
        .encode(
            x=alt.X(
                f"{x_column}:T",
                title=x_column,
                axis=alt.Axis(format=CHART_TIME_AXIS_FORMAT),
            ),
            y=alt.Y("MW:Q", title="MW", stack=None),
            color=alt.Color(
                "Serie:N",
                title="",
                scale=alt.Scale(
                    domain=value_columns,
                    range=[SERIES_COLORS.get(column, "#2f6f9f") for column in value_columns],
                ),
                legend=alt.Legend(orient="top", direction="horizontal"),
            ),
            tooltip=[
                alt.Tooltip(f"{x_column}:T", title=x_column, format=CHART_TIME_TOOLTIP_FORMAT),
                alt.Tooltip("Serie:N", title="Serie"),
                alt.Tooltip("MW:Q", title="MW", format=".0f"),
            ],
        )
        .properties(height=height)
    )


def build_single_series_line_chart(
    chart_frame: pd.DataFrame,
    *,
    x_column: str,
    y_column: str,
    y_title: str,
    height: int,
) -> alt.Chart:
    return style_chart_axis(
        alt.Chart(chart_frame)
        .mark_line(point={"filled": True, "size": 42}, strokeWidth=2.6)
        .encode(
            x=alt.X(
                f"{x_column}:T",
                title=x_column,
                axis=alt.Axis(format=CHART_TIME_AXIS_FORMAT),
            ),
            y=alt.Y(f"{y_column}:Q", title=y_title),
            color=alt.value(SERIES_COLORS.get(y_column, "#2f6f9f")),
            tooltip=[
                alt.Tooltip(f"{x_column}:T", title=x_column, format=CHART_TIME_TOOLTIP_FORMAT),
                alt.Tooltip(f"{y_column}:Q", title=y_title, format=".1f"),
            ],
        )
        .properties(height=height)
    )


def render_system_overview(overview_frame: pd.DataFrame) -> None:
    if overview_frame.empty:
        return

    energy_chart = overview_frame[
        ["TargetTimePeninsular", "demanda", "renewable_supply"]
    ].rename(
        columns={
            "TargetTimePeninsular": "Hora peninsular",
            "demanda": "Demanda MW",
            "renewable_supply": "Renovable MW",
        }
    )
    st.subheader("Demanda y generación renovable")
    st.caption("Comparación horaria entre demanda prevista y generación solar y eólica agregada.")
    st.altair_chart(
        build_multi_series_area_chart(
            energy_chart,
            x_column="Hora peninsular",
            value_columns=["Demanda MW", "Renovable MW"],
            height=320,
        ),
        width="stretch",
    )

    if "net_load" in overview_frame:
        net_load_chart = overview_frame[["TargetTimePeninsular", "net_load"]].rename(
            columns={
                "TargetTimePeninsular": "Hora peninsular",
                "net_load": "Demanda residual MW",
            }
        )
        st.subheader("Demanda residual prevista")
        st.caption("Demanda que queda tras restar la generación renovable prevista.")
        st.altair_chart(
            build_single_series_line_chart(
                net_load_chart,
                x_column="Hora peninsular",
                y_column="Demanda residual MW",
                y_title="Demanda residual MW",
                height=280,
            ),
            width="stretch",
        )
        render_bess_simulation(build_bess_simulation_frame(overview_frame))

    if "coverage_pct" in overview_frame.columns:
        coverage_chart = overview_frame[
            ["TargetTimePeninsular", "coverage_pct"]
        ].rename(
            columns={
                "TargetTimePeninsular": "Hora peninsular",
                "coverage_pct": "Cobertura bruta %",
            }
        )
        st.subheader("Cobertura renovable")
        st.caption("Porcentaje de la demanda cubierto por generación solar y eólica.")
        st.altair_chart(
            build_single_series_line_chart(
                coverage_chart,
                x_column="Hora peninsular",
                y_column="Cobertura bruta %",
                y_title="Cobertura bruta %",
                height=280,
            ),
            width="stretch",
        )


def build_target_display_frame(target_frame: pd.DataFrame) -> pd.DataFrame:
    source_frame = target_frame.copy()
    source_frame["ModelFamily"] = source_frame.apply(display_model_family, axis=1)
    display_frame = source_frame[
        [
            "TargetTimePeninsular",
            "Strategy",
            "ModelFamily",
            "PredictedMW",
            "OfficialForecastMW",
            "RenewableSupplyMW",
            "CoveragePct",
        ]
    ].copy()
    display_frame["TargetTimePeninsular"] = display_frame["TargetTimePeninsular"].dt.strftime(
        "%Y-%m-%d %H:%M"
    )
    return display_frame.rename(
        columns={
            "TargetTimePeninsular": "Hora peninsular",
            "Strategy": "Estrategia",
            "ModelFamily": "Modelo",
            "PredictedMW": "Predicción MW",
            "OfficialForecastMW": "Forecast oficial MW",
            "RenewableSupplyMW": "Renovable MW",
            "CoveragePct": "Cobertura bruta %",
        }
    )


def build_focused_y_domain(values: pd.Series) -> list[float] | None:
    numeric_values = pd.to_numeric(values, errors="coerce").dropna()
    if numeric_values.empty:
        return None

    y_min = float(numeric_values.min())
    y_max = float(numeric_values.max())
    span = y_max - y_min
    padding = span * 0.10 if span > 0 else max(abs(y_min) * 0.05, 1.0)
    lower = y_min - padding
    upper = y_max + padding

    if y_min >= 0:
        lower = max(0.0, lower)

    return [lower, upper]


def build_target_prediction_chart(chart_source: pd.DataFrame) -> alt.Chart:
    y_domain = build_focused_y_domain(chart_source["Predicción MW"])
    return style_chart_axis(
        alt.Chart(chart_source)
        .mark_line(point={"filled": True, "size": 42}, strokeWidth=2.6)
        .encode(
            x=alt.X(
                "Hora peninsular:T",
                title="Hora peninsular",
                axis=alt.Axis(format=CHART_TIME_AXIS_FORMAT),
            ),
            y=alt.Y(
                "Predicción MW:Q",
                title="Predicción MW",
                scale=alt.Scale(domain=y_domain),
            ),
            color=alt.value(SERIES_COLORS["PredicciÃ³n MW"]),
            tooltip=[
                alt.Tooltip(
                    "Hora peninsular:T",
                    title="Hora peninsular",
                    format=CHART_TIME_TOOLTIP_FORMAT,
                ),
                alt.Tooltip("Predicción MW:Q", title="Predicción MW", format=".2f"),
            ],
        )
        .properties(height=320)
    )


def render_prediction_view(payload: dict[str, Any]) -> None:
    frame = build_prediction_frame(payload)
    summary_frame = build_daily_summary_frame(payload)
    meta = extract_meta(payload)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Fecha objetivo", meta["target_date"])
    with col2:
        st.metric("Generada", format_generated_at_peninsular(meta["generated_at_utc"]))
    with col3:
        st.metric("Fuente", FORECAST_SOURCE_LABELS.get(meta["forecast_source"], meta["forecast_source"]))
    if frame.empty:
        render_empty_state()
        return

    strategy_options, default_strategy, _ = resolve_strategy_selection(
        frame,
        selected_strategy=None,
    )
    strategy_selection = st.segmented_control(
        "Estrategia operativa",
        options=strategy_options,
        default=default_strategy,
        selection_mode="single",
    )
    _, strategy, strategy_frame = resolve_strategy_selection(
        frame,
        selected_strategy=strategy_selection,
    )

    render_daily_summary(summary_frame, strategy)
    overview_frame = build_strategy_overview_frame(strategy_frame, strategy)
    render_system_overview(overview_frame)

    target_options, default_target, target_frame = resolve_target_selection(
        frame,
        strategy=strategy,
        selected_target=None,
    )
    target_selection = st.segmented_control(
        "Variable",
        options=target_options,
        default=default_target,
        selection_mode="single",
    )
    _, resolved_target, target_frame = resolve_target_selection(
        frame,
        strategy=strategy,
        selected_target=target_selection,
    )

    if target_frame.empty:
        st.warning(
            f"No hay filas disponibles para la estrategia `{strategy}` y la variable `{resolved_target or 'pendiente'}`."
        )
        return

    render_target_context(target_frame, forecast_source=meta["forecast_source"])

    chart_source = target_frame[["TargetTimePeninsular", "PredictedMW"]].rename(
        columns={
            "TargetTimePeninsular": "Hora peninsular",
            "PredictedMW": "Predicción MW",
        }
    )
    st.subheader("Predicción horaria por variable")
    st.caption("Serie prevista para la estrategia y la variable seleccionadas.")
    st.altair_chart(build_target_prediction_chart(chart_source), width="stretch")

    st.dataframe(
        build_target_display_frame(target_frame),
        width="stretch",
        hide_index=True,
    )


def main() -> None:
    configure_page()
    inject_app_styles()
    st.title("Predicción operativa de mañana")
    st.caption(f"La app lee `{LATEST_JSON_HINT}` al abrirse y muestra la predicción operativa disponible.")

    if "prediction_payload" not in st.session_state:
        st.session_state["prediction_payload"] = load_latest_prediction_payload()
    if "forecast_source" not in st.session_state:
        st.session_state["forecast_source"] = resolve_initial_forecast_source(
            st.session_state["prediction_payload"]
        )

    regeneration_available = can_regenerate_prediction()
    loaded_source = resolve_initial_forecast_source(st.session_state["prediction_payload"])
    source_options = list(FORECAST_SOURCE_LABELS.keys()) if regeneration_available else [loaded_source]

    selected_source = st.segmented_control(
        "Fuente de predicción",
        options=source_options,
        format_func=lambda key: FORECAST_SOURCE_LABELS[key],
        default=st.session_state["forecast_source"]
        if st.session_state["forecast_source"] in source_options
        else loaded_source,
        selection_mode="single",
    )
    selected_source = resolve_forecast_source_selection(
        selected_source=selected_source,
        previous_source=st.session_state.get("forecast_source"),
    )
    st.session_state["forecast_source"] = selected_source

    if regeneration_available:
        col_button, col_status = st.columns([1, 2])
        with col_button:
            button_label = f"Generar predicción de mañana ({FORECAST_SOURCE_LABELS[selected_source]})"
            if st.button(button_label, type="primary", width="stretch"):
                try:
                    with st.spinner("Descargando datos en vivo y construyendo el panel operativo..."):
                        st.session_state["prediction_payload"] = generate_operational_prediction(
                            force_live=True,
                            forecast_source=selected_source,
                        )
                    st.success("Predicción generada y exportada correctamente.")
                except Exception as error:  # noqa: BLE001
                    st.error(str(error))
    else:
        col_status = st.container()

    with col_status:
        if st.session_state["prediction_payload"] is None:
            st.warning("Sin salida previa cargada.")
        else:
            payload_source = resolve_initial_forecast_source(st.session_state["prediction_payload"])
            if payload_matches_selected_forecast_source(
                st.session_state["prediction_payload"],
                selected_source,
            ):
                st.success(
                    f"Se ha cargado una predicción operativa disponible para {FORECAST_SOURCE_LABELS[payload_source]}."
                )
            else:
                st.warning(
                    "La predicción cargada pertenece a "
                    f"{FORECAST_SOURCE_LABELS[payload_source]}, pero has seleccionado "
                    f"{FORECAST_SOURCE_LABELS[selected_source]}. Genera una nueva predicción para evitar mezclar fuentes."
                )

    payload = st.session_state["prediction_payload"]
    if payload is None:
        render_empty_state()
        return
    if not payload_matches_selected_forecast_source(payload, selected_source):
        st.info(
            f"No se muestra la predicción cargada porque no corresponde a {FORECAST_SOURCE_LABELS[selected_source]}."
        )
        return

    render_prediction_view(payload)


if __name__ == "__main__":
    main()
