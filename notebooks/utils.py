from __future__ import annotations

import html
import json
import math
import os
import re
import sqlite3
import time
import unicodedata
import urllib.parse
import urllib.request
import warnings
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence
from urllib.error import HTTPError, URLError
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd


# ---------------------------------------------------------------------------
# Project configuration and environment
# ---------------------------------------------------------------------------


NOTEBOOK_SEQUENCE: tuple[str, ...] = (
    "01_fuentes_y_contexto",
    "02_limpieza_y_estandarizacion",
    "03_descripcion_datos",
    "04_analisis_temporal",
    "05_dataset_modelado",
    "06_baselines",
    "07_modelos_estadisticos",
    "08_prophet",
    "09_modelos_boosting",
    "10_modelos_secuenciales",
    "11_modelo_hibrido",
    "12_comparacion_modelos",
    "13_net_load_y_duck_curve",
    "14_demanda_residual_y_precio",
    "15_conclusiones",
    "16_prediccion_manana",
)

DEFAULT_OPEN_METEO_POINTS: tuple[str, ...] = (
    "43.36,-8.41",
    "43.46,-3.80",
    "42.34,-3.70",
    "41.65,-4.72",
    "41.65,-0.88",
    "41.62,0.62",
    "40.42,-3.70",
    "39.47,-6.37",
    "39.47,-0.38",
    "37.39,-5.99",
    "37.99,-1.13",
    "36.84,-2.46",
)


@dataclass(frozen=True)
class ProjectSettings:
    esios_api_key: str
    omie_base_url: str
    open_meteo_points: tuple[str, ...]
    peninsular_timezone: str
    training_start: str
    training_end: str
    db_path: Path

    def as_display_rows(self) -> list[dict[str, str]]:
        return [
            {"Parametro": "PENINSULAR_TIMEZONE", "Valor": self.peninsular_timezone},
            {"Parametro": "TRAINING_START", "Valor": self.training_start},
            {"Parametro": "TRAINING_END", "Valor": self.training_end},
            {"Parametro": "DB_PATH", "Valor": str(self.db_path)},
            {
                "Parametro": "OPEN_METEO_POINTS",
                "Valor": "; ".join(self.open_meteo_points),
            },
            {
                "Parametro": "ESIOS_API_KEY",
                "Valor": "configurada" if self.esios_api_key else "pendiente",
            },
        ]


@dataclass(frozen=True)
class OperationalPredictionSettings:
    prediction_mode: str
    prediction_target_date: date | None
    prediction_horizon_hours: int
    prediction_output_dir: Path
    prediction_use_live_apis: bool

    def as_display_rows(self) -> list[dict[str, str]]:
        return [
            {"Parametro": "PREDICTION_MODE", "Valor": self.prediction_mode},
            {
                "Parametro": "PREDICTION_TARGET_DATE",
                "Valor": self.prediction_target_date.isoformat()
                if self.prediction_target_date
                else "tomorrow_dynamic",
            },
            {
                "Parametro": "PREDICTION_HORIZON_HOURS",
                "Valor": str(self.prediction_horizon_hours),
            },
            {
                "Parametro": "PREDICTION_OUTPUT_DIR",
                "Valor": str(self.prediction_output_dir),
            },
            {
                "Parametro": "PREDICTION_USE_LIVE_APIS",
                "Valor": str(self.prediction_use_live_apis),
            },
        ]


def notebooks_dir() -> Path:
    return Path(__file__).resolve().parent


def project_root() -> Path:
    return notebooks_dir().parent


def load_env_file(path: Path | None = None, override: bool = False) -> dict[str, str]:
    env_path = path or (project_root() / ".env")
    loaded: dict[str, str] = {}
    if not env_path.exists():
        return loaded

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        loaded[key] = value
        if override or key not in os.environ:
            os.environ[key] = value
    return loaded


def load_settings() -> ProjectSettings:
    load_env_file()
    root = project_root()
    raw_db_path = os.getenv("DB_PATH", "./data/tfg.db")
    db_path = Path(raw_db_path)
    if not db_path.is_absolute():
        db_path = (root / db_path).resolve()

    raw_points = os.getenv(
        "OPEN_METEO_POINTS",
        ";".join(DEFAULT_OPEN_METEO_POINTS),
    )
    points = tuple(point.strip() for point in raw_points.split(";") if point.strip())

    return ProjectSettings(
        esios_api_key=os.getenv("ESIOS_API_KEY", ""),
        omie_base_url=os.getenv("OMIE_BASE_URL", "https://www.omie.es/es"),
        open_meteo_points=points,
        peninsular_timezone=os.getenv("PENINSULAR_TIMEZONE", "Europe/Madrid"),
        training_start=os.getenv("TRAINING_START", "2021-03-23"),
        training_end=os.getenv("TRAINING_END", "2026-04-06"),
        db_path=db_path,
    )


def parse_bool_env(value: str | None, *, default: bool) -> bool:
    if value is None or value == "":
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "si", "s"}:
        return True
    if normalized in {"0", "false", "no", "n"}:
        return False
    raise ValueError(f"Valor booleano no soportado: {value}")


def load_prediction_settings() -> OperationalPredictionSettings:
    load_env_file()
    root = project_root()
    mode = os.getenv("PREDICTION_MODE", "tomorrow").strip().lower()
    if mode not in {"tomorrow", "fixed_date"}:
        raise ValueError("PREDICTION_MODE debe ser 'tomorrow' o 'fixed_date'.")

    raw_target_date = os.getenv("PREDICTION_TARGET_DATE", "").strip()
    target_date = parse_iso_date(raw_target_date) if raw_target_date else None
    horizon_hours = int(os.getenv("PREDICTION_HORIZON_HOURS", "24"))
    if horizon_hours <= 0:
        raise ValueError("PREDICTION_HORIZON_HOURS debe ser positivo.")

    raw_output_dir = os.getenv("PREDICTION_OUTPUT_DIR", "./data/predictions")
    output_dir = Path(raw_output_dir)
    if not output_dir.is_absolute():
        output_dir = (root / output_dir).resolve()

    return OperationalPredictionSettings(
        prediction_mode=mode,
        prediction_target_date=target_date,
        prediction_horizon_hours=horizon_hours,
        prediction_output_dir=output_dir,
        prediction_use_live_apis=parse_bool_env(
            os.getenv("PREDICTION_USE_LIVE_APIS"),
            default=True,
        ),
    )


def resolve_prediction_target_date(
    settings: OperationalPredictionSettings,
    *,
    now: datetime | None = None,
    timezone_name: str = "Europe/Madrid",
) -> date:
    if settings.prediction_target_date is not None:
        return settings.prediction_target_date
    if settings.prediction_mode != "tomorrow":
        raise ValueError("PREDICTION_TARGET_DATE es obligatorio si PREDICTION_MODE no es tomorrow.")
    zone = ZoneInfo(timezone_name)
    localized_now = (now or datetime.now(zone)).astimezone(zone)
    return localized_now.date() + timedelta(days=1)


def build_prediction_time_index(
    target_date: date,
    *,
    horizon_hours: int = 24,
    timezone_name: str = "Europe/Madrid",
) -> list[dict[str, str | int]]:
    zone = ZoneInfo(timezone_name)
    start = datetime(
        target_date.year,
        target_date.month,
        target_date.day,
        0,
        0,
        tzinfo=zone,
    )
    rows: list[dict[str, str | int]] = []
    for hour_offset in range(horizon_hours):
        local_dt = start + timedelta(hours=hour_offset)
        utc_dt = local_dt.astimezone(timezone.utc)
        rows.append(
            {
                "target_time_peninsular": local_dt.isoformat(),
                "target_time_utc": utc_dt.isoformat(),
                "date_peninsular": local_dt.date().isoformat(),
                "hour_local": local_dt.hour,
            }
        )
    return rows


def normalize_dashboard_prediction_row(row: dict[str, Any]) -> dict[str, Any]:
    normalized = {
        "target": row["Target"],
        "strategy": row["Strategy"],
        "model_family": row["ModelFamily"],
        "target_time_utc": row["TargetTimeUTC"],
        "target_time_peninsular": row["TargetTimePeninsular"],
        "predicted_mw": round(float(row["PredictedMW"]), 2),
    }
    optional_fields = {
        "ModelSourceNotebook": "model_source_notebook",
        "OperationalSource": "operational_source",
        "ModelInferenceStatus": "model_inference_status",
        "OfficialForecastMW": "official_forecast_mw",
        "DemandMW": "demand_mw",
        "SolarMW": "solar_mw",
        "WindMW": "wind_mw",
        "RenewableSupplyMW": "renewable_supply_mw",
        "CoveragePct": "coverage_pct",
        "CoveragePctCapped": "coverage_pct_capped",
    }
    for source_key, output_key in optional_fields.items():
        if source_key not in row or row[source_key] is None:
            continue
        value = row[source_key]
        if source_key in {
            "OfficialForecastMW",
            "DemandMW",
            "SolarMW",
            "WindMW",
            "RenewableSupplyMW",
            "CoveragePct",
            "CoveragePctCapped",
        }:
            value = round(float(value), 2)
        normalized[output_key] = value
    return normalized


def normalize_dashboard_daily_summary_row(row: dict[str, Any]) -> dict[str, Any]:
    normalized = {
        "strategy": row["Strategy"],
        "net_load_mean_mw": round(float(row["NetLoadMeanMW"]), 2),
        "net_load_min_mw": round(float(row["NetLoadMinMW"]), 2),
        "net_load_max_mw": round(float(row["NetLoadMaxMW"]), 2),
        "renewable_supply_mean_mw": round(float(row["RenewableSupplyMeanMW"]), 2),
        "coverage_mean_pct": round(float(row["CoverageMeanPct"]), 2),
        "coverage_max_pct": round(float(row["CoverageMaxPct"]), 2),
        "coverage_capped_mean_pct": round(float(row["CoverageCappedMeanPct"]), 2),
        "hours_coverage_above_50": int(row["HoursCoverageAbove50"]),
        "hours_coverage_above_80": int(row["HoursCoverageAbove80"]),
        "hours_coverage_above_100": int(row["HoursCoverageAbove100"]),
        "hours_net_load_below_zero": int(row["HoursNetLoadBelowZero"]),
        "peak_net_load_hour_peninsular": str(row["PeakNetLoadHourPeninsular"]),
    }
    return normalized


def build_dashboard_prediction_payload(
    prediction_rows: Sequence[dict[str, Any]],
    *,
    target_date: date,
    horizon_hours: int = 24,
    generated_at: datetime | None = None,
    timezone_name: str = "Europe/Madrid",
    daily_summary_rows: Sequence[dict[str, Any]] | None = None,
    forecast_source: str = "esios",
) -> dict[str, Any]:
    generated = generated_at or datetime.now(timezone.utc)
    return {
        "schema_version": "prediction_dashboard_v1",
        "target_date": target_date.isoformat(),
        "timezone": timezone_name,
        "generated_at_utc": generated.astimezone(timezone.utc).isoformat(),
        "horizon_hours": horizon_hours,
        "forecast_source": forecast_source,
        "predictions": [
            normalize_dashboard_prediction_row(row)
            for row in sorted(
                prediction_rows,
                key=lambda item: (
                    item["Target"],
                    item["Strategy"],
                    item["TargetTimeUTC"],
                ),
            )
        ],
        "daily_summary": [
            normalize_dashboard_daily_summary_row(row)
            for row in sorted(
                daily_summary_rows or [],
                key=lambda item: item["Strategy"],
            )
        ],
    }


def write_dashboard_prediction_exports(
    prediction_rows: Sequence[dict[str, Any]],
    *,
    target_date: date,
    output_dir: Path,
    horizon_hours: int = 24,
    timezone_name: str = "Europe/Madrid",
    daily_summary_rows: Sequence[dict[str, Any]] | None = None,
    forecast_source: str = "esios",
) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = build_dashboard_prediction_payload(
        prediction_rows,
        target_date=target_date,
        horizon_hours=horizon_hours,
        timezone_name=timezone_name,
        daily_summary_rows=daily_summary_rows,
        forecast_source=forecast_source,
    )
    json_path = output_dir / f"prediction_dashboard_{target_date.isoformat()}.json"
    latest_json_path = output_dir / "prediction_dashboard_latest.json"
    csv_path = output_dir / f"prediction_dashboard_{target_date.isoformat()}.csv"
    latest_csv_path = output_dir / "prediction_dashboard_latest.csv"

    serialized = json.dumps(payload, ensure_ascii=False, indent=2)
    json_path.write_text(serialized, encoding="utf-8")
    latest_json_path.write_text(serialized, encoding="utf-8")

    pd.DataFrame(payload["predictions"]).to_csv(csv_path, index=False)
    pd.DataFrame(payload["predictions"]).to_csv(latest_csv_path, index=False)

    return {
        "json": str(json_path),
        "latest_json": str(latest_json_path),
        "csv": str(csv_path),
        "latest_csv": str(latest_csv_path),
    }


def ensure_runtime_dirs(settings: ProjectSettings | None = None) -> None:
    resolved = settings or load_settings()
    resolved.db_path.parent.mkdir(parents=True, exist_ok=True)
    (project_root() / "data" / "checkpoints").mkdir(parents=True, exist_ok=True)


def parse_iso_date(value: str) -> date:
    return date.fromisoformat(value)


def subtract_calendar_months(anchor: date, months: int) -> date:
    if months < 0:
        raise ValueError("months debe ser un entero positivo.")

    year = anchor.year
    month = anchor.month - months
    while month <= 0:
        month += 12
        year -= 1

    month_lengths = [
        31,
        29 if year % 4 == 0 and (year % 100 != 0 or year % 400 == 0) else 28,
        31,
        30,
        31,
        30,
        31,
        31,
        30,
        31,
        30,
        31,
    ]
    day = min(anchor.day, month_lengths[month - 1])
    return date(year, month, day)


def compute_ingestion_window(
    *,
    training_start: str,
    training_end: str,
    real_ingest_months: int,
) -> tuple[date, date]:
    ingestion_end = parse_iso_date(training_end)
    configured_start = parse_iso_date(training_start)
    window_start_candidate = subtract_calendar_months(
        ingestion_end,
        real_ingest_months,
    )
    ingestion_start = max(configured_start, window_start_candidate)
    return ingestion_start, ingestion_end


def resolve_modeling_window(
    *,
    fallback_start: str,
    fallback_end: str,
) -> tuple[str, str]:
    modeling_start = os.getenv("MODELING_START", fallback_start)
    modeling_end = os.getenv("MODELING_END", fallback_end)
    if parse_iso_date(modeling_start) > parse_iso_date(modeling_end):
        raise ValueError("MODELING_START no puede ser posterior a MODELING_END.")
    return modeling_start, modeling_end


def filter_rows_by_iso_date_window(
    rows: Sequence[dict[str, Any]],
    *,
    start_date: str,
    end_date: str,
    date_key: str,
) -> list[dict[str, Any]]:
    start = parse_iso_date(start_date)
    end = parse_iso_date(end_date)
    if start > end:
        raise ValueError("start_date no puede ser posterior a end_date.")

    filtered_rows: list[dict[str, Any]] = []
    for row in rows:
        raw_value = row.get(date_key)
        if not raw_value:
            continue
        current = parse_iso_date(str(raw_value))
        if start <= current <= end:
            filtered_rows.append(dict(row))
    return filtered_rows


def temporal_tuning_split_indices(
    *,
    total_rows: int,
    validation_fraction: float = 0.20,
    min_train_rows: int = 48,
    min_validation_rows: int = 24,
) -> dict[str, Any]:
    if total_rows <= 0:
        raise ValueError("total_rows debe ser positivo.")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction debe estar en el intervalo (0, 1).")
    if min_train_rows <= 0 or min_validation_rows <= 0:
        raise ValueError("min_train_rows y min_validation_rows deben ser positivos.")

    validation_rows = max(
        min_validation_rows,
        math.ceil(total_rows * validation_fraction),
    )
    train_rows = total_rows - validation_rows
    if train_rows < min_train_rows:
        raise ValueError(
            "No hay suficientes filas para crear un split temporal de tuning "
            f"con {min_train_rows} filas de train y {min_validation_rows} de validacion."
        )

    return {
        "train_start_index": 0,
        "train_end_index": train_rows - 1,
        "validation_start_index": train_rows,
        "validation_end_index": total_rows - 1,
        "train_rows": train_rows,
        "validation_rows": validation_rows,
        "validation_fraction": validation_fraction,
    }


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _abs_or_zero(value: Any) -> float:
    return abs(float(value)) if _is_finite_number(value) else 0.0


def infer_statistical_search_space(
    *,
    adf_pvalue: float | None,
    kpss_pvalue: float | None = None,
    acf_by_lag: dict[int, float | None],
    pacf_by_lag: dict[int, float | None],
    seasonal_lag: int = 24,
    weekly_lag: int | None = 168,
    stationarity_alpha: float = 0.05,
    moderate_threshold: float = 0.20,
    strong_threshold: float = 0.35,
) -> dict[str, Any]:
    """Infer a compact ARIMA search space from time-series diagnostics.

    The output is intentionally conservative: it opens candidate families only
    when stationarity and autocorrelation diagnostics justify the extra cost.
    """

    if seasonal_lag <= 1:
        raise ValueError("seasonal_lag debe ser mayor que 1.")
    if not 0 < stationarity_alpha < 1:
        raise ValueError("stationarity_alpha debe estar en el intervalo (0, 1).")
    if not 0 < moderate_threshold <= strong_threshold < 1:
        raise ValueError("Los umbrales de autocorrelacion deben estar en (0, 1).")

    rationale: list[str] = []
    adf_nonstationary = adf_pvalue is None or not _is_finite_number(adf_pvalue) or float(adf_pvalue) >= stationarity_alpha
    kpss_nonstationary = (
        kpss_pvalue is not None
        and _is_finite_number(kpss_pvalue)
        and float(kpss_pvalue) < stationarity_alpha
    )
    nonstationary = adf_nonstationary or kpss_nonstationary
    d_values = [0, 1] if nonstationary else [0]
    if nonstationary:
        evidence_bits: list[str] = []
        if adf_nonstationary:
            evidence_bits.append(
                f"ADF p-value={adf_pvalue} no rechaza raiz unitaria al {stationarity_alpha:.0%}"
            )
        if kpss_nonstationary:
            evidence_bits.append(
                f"KPSS p-value={float(kpss_pvalue):.4f} rechaza estacionariedad al {stationarity_alpha:.0%}"
            )
        rationale.append(
            f"{' y '.join(evidence_bits)}; se permite d=1."
        )
    else:
        stable_bits: list[str] = []
        if adf_pvalue is not None and _is_finite_number(adf_pvalue):
            stable_bits.append(f"ADF p-value={float(adf_pvalue):.4f} rechaza raiz unitaria")
        if kpss_pvalue is None or not _is_finite_number(kpss_pvalue):
            stable_bits.append("KPSS no concluyente o no disponible")
        else:
            stable_bits.append(
                f"KPSS p-value={float(kpss_pvalue):.4f} compatible con estacionariedad"
            )
        rationale.append(
            f"{' y '.join(stable_bits)}; se mantiene d=0 como candidato principal."
        )

    acf_lag1 = _abs_or_zero(acf_by_lag.get(1))
    acf_lag2 = _abs_or_zero(acf_by_lag.get(2))
    pacf_lag1 = _abs_or_zero(pacf_by_lag.get(1))
    pacf_lag2 = _abs_or_zero(pacf_by_lag.get(2))
    short_memory = max(acf_lag1, acf_lag2, pacf_lag1, pacf_lag2)

    p_values = [0, 1]
    q_values = [0, 1]
    if short_memory >= strong_threshold:
        p_values.append(2)
        q_values.append(2)
        rationale.append(
            f"ACF/PACF corta maxima={short_memory:.3f}; se prueban p/q hasta 2."
        )
    else:
        rationale.append(
            f"ACF/PACF corta maxima={short_memory:.3f}; se limita p/q a 0-1."
        )

    seasonal_acf = _abs_or_zero(acf_by_lag.get(seasonal_lag))
    seasonal_pacf = _abs_or_zero(pacf_by_lag.get(seasonal_lag))
    weekly_signal = 0.0
    if weekly_lag is not None and weekly_lag > seasonal_lag:
        weekly_signal = max(
            _abs_or_zero(acf_by_lag.get(weekly_lag)),
            _abs_or_zero(pacf_by_lag.get(weekly_lag)),
        )

    seasonal_signal = max(seasonal_acf, seasonal_pacf, weekly_signal)
    seasonal_periods: list[int] = [seasonal_lag]
    if weekly_lag is not None and weekly_lag > seasonal_lag and weekly_signal >= moderate_threshold:
        seasonal_periods.append(weekly_lag)

    if seasonal_signal >= moderate_threshold:
        seasonal_d_values = [0, 1]
        seasonal_p_values = [0, 1]
        seasonal_q_values = [0, 1]
        rationale.append(
            f"ACF/PACF en lag {seasonal_lag}={max(seasonal_acf, seasonal_pacf):.3f}; se habilita estacionalidad diaria."
        )
        if weekly_lag is not None and weekly_lag > seasonal_lag and weekly_signal >= moderate_threshold:
            rationale.append(
                f"ACF/PACF en lag {weekly_lag}={weekly_signal:.3f}; se habilita tambien estacionalidad semanal horaria."
            )
    else:
        seasonal_d_values = [0]
        seasonal_p_values = [0]
        seasonal_q_values = [0]
        rationale.append(
            f"ACF/PACF en lag {seasonal_lag}={seasonal_signal:.3f}; no se fuerza componente estacional."
        )

    return {
        "d_values": d_values,
        "p_values": sorted(set(p_values)),
        "q_values": sorted(set(q_values)),
        "seasonal_d_values": seasonal_d_values,
        "seasonal_p_values": seasonal_p_values,
        "seasonal_q_values": seasonal_q_values,
        "seasonal_periods": seasonal_periods,
        "rationale": rationale,
    }


def _ordered_nonseasonal_orders(search_space: dict[str, Any]) -> list[tuple[int, int, int]]:
    orders: list[tuple[int, int, int]] = []
    for d_value in search_space["d_values"]:
        for p_value in search_space["p_values"]:
            for q_value in search_space["q_values"]:
                if p_value == 0 and d_value == 0 and q_value == 0:
                    continue
                if p_value + q_value > 2:
                    continue
                orders.append((int(p_value), int(d_value), int(q_value)))
    return sorted(set(orders), key=lambda order: (order[1], order[0] + order[2], order[0], order[2]))


def _ordered_seasonal_orders(
    search_space: dict[str, Any],
    *,
    seasonal_periods: Sequence[int],
) -> list[tuple[int, int, int, int]]:
    seasonal_orders: list[tuple[int, int, int, int]] = []
    for seasonal_period in seasonal_periods:
        for seasonal_d in search_space["seasonal_d_values"]:
            for seasonal_p in search_space["seasonal_p_values"]:
                for seasonal_q in search_space["seasonal_q_values"]:
                    if seasonal_p == 0 and seasonal_d == 0 and seasonal_q == 0:
                        continue
                    if seasonal_p + seasonal_q > 1:
                        continue
                    seasonal_orders.append((int(seasonal_p), int(seasonal_d), int(seasonal_q), int(seasonal_period)))

    if not seasonal_orders:
        return [(0, 0, 0, 0)]
    return sorted(
        set(seasonal_orders),
        key=lambda order: (order[3], order[1], order[0] + order[2], order[0], order[2]),
    )


def _balanced_nonseasonal_orders(
    nonseasonal_orders: Sequence[tuple[int, int, int]],
    *,
    max_candidates: int,
) -> list[tuple[int, int, int]]:
    if max_candidates >= len(nonseasonal_orders):
        return list(nonseasonal_orders)

    grouped_orders: dict[int, list[tuple[int, int, int]]] = {}
    for order in nonseasonal_orders:
        grouped_orders.setdefault(int(order[1]), []).append(order)

    selected: list[tuple[int, int, int]] = []
    position = 0
    d_levels = sorted(grouped_orders)
    while len(selected) < max_candidates:
        made_progress = False
        for d_value in d_levels:
            group = grouped_orders[d_value]
            if position < len(group):
                selected.append(group[position])
                made_progress = True
                if len(selected) >= max_candidates:
                    break
        if not made_progress:
            break
        position += 1
    return selected


def _append_candidate_pair_once(
    selected_pairs: list[tuple[tuple[int, int, int], tuple[int, int, int, int]]],
    candidate_pair: tuple[tuple[int, int, int], tuple[int, int, int, int]] | None,
    *,
    max_candidates: int,
) -> None:
    if candidate_pair is None or candidate_pair in selected_pairs or len(selected_pairs) >= max_candidates:
        return
    selected_pairs.append(candidate_pair)


def _balanced_sarima_candidate_pairs(
    candidate_pairs: Sequence[tuple[tuple[int, int, int], tuple[int, int, int, int]]],
    *,
    seasonal_periods: Sequence[int],
    max_candidates: int,
) -> list[tuple[tuple[int, int, int], tuple[int, int, int, int]]]:
    if max_candidates >= len(candidate_pairs):
        return list(candidate_pairs)

    selected_pairs: list[tuple[tuple[int, int, int], tuple[int, int, int, int]]] = []

    for seasonal_period in seasonal_periods:
        pair = next(
            (
                candidate_pair
                for candidate_pair in candidate_pairs
                if candidate_pair[1][3] == seasonal_period and candidate_pair[1][1] == 1
            ),
            None,
        )
        if pair is None:
            pair = next(
                (
                    candidate_pair
                    for candidate_pair in candidate_pairs
                    if candidate_pair[1][3] == seasonal_period
                ),
                None,
            )
        _append_candidate_pair_once(selected_pairs, pair, max_candidates=max_candidates)

    for predicate in (
        lambda pair: pair[0][1] == 1,
        lambda pair: pair[1][1] == 1,
    ):
        pair = next((candidate_pair for candidate_pair in candidate_pairs if predicate(candidate_pair)), None)
        _append_candidate_pair_once(selected_pairs, pair, max_candidates=max_candidates)

    for candidate_pair in candidate_pairs:
        _append_candidate_pair_once(selected_pairs, candidate_pair, max_candidates=max_candidates)
        if len(selected_pairs) >= max_candidates:
            break
    return selected_pairs


def validate_statistical_candidate_coverage(
    search_space: dict[str, Any],
    candidate_specs: Sequence[dict[str, Any]],
    *,
    model_family: str,
) -> dict[str, Any]:
    d_targets = sorted({int(value) for value in search_space.get("d_values", []) if int(value) == 1})
    seasonal_d_targets = sorted(
        {int(value) for value in search_space.get("seasonal_d_values", []) if int(value) == 1}
    )
    expected_periods = sorted(
        {
            int(period)
            for period in search_space.get("seasonal_periods", [])
            if int(period) > 0
        }
    )

    candidate_orders = [tuple(spec.get("order", (0, 0, 0))) for spec in candidate_specs]
    seasonal_orders = [tuple(spec.get("seasonal_order", (0, 0, 0, 0))) for spec in candidate_specs]

    has_d1_candidate = any(int(order[1]) == 1 for order in candidate_orders)
    has_seasonal_d1_candidate = any(int(order[1]) == 1 for order in seasonal_orders if len(order) == 4)
    covered_periods = sorted({int(order[3]) for order in seasonal_orders if len(order) == 4 and int(order[3]) > 0})
    missing_periods = [period for period in expected_periods if period not in covered_periods]

    warning_bits: list[str] = []
    if d_targets and not has_d1_candidate:
        warning_bits.append("El diagnostico habilita d=1 pero ningun candidato lo representa.")
    if model_family in {"SARIMA", "SARIMAX"} and seasonal_d_targets and not has_seasonal_d1_candidate:
        warning_bits.append("El diagnostico habilita D=1 pero ningun candidato SARIMA lo representa.")
    if model_family in {"SARIMA", "SARIMAX"} and missing_periods:
        warning_bits.append(f"Faltan periodos estacionales diagnosticados: {missing_periods}.")

    return {
        "ModelFamily": model_family,
        "CoverageStatus": "warning" if warning_bits else "ok",
        "CandidateCount": len(candidate_specs),
        "HasD1Candidate": has_d1_candidate,
        "HasSeasonalD1Candidate": has_seasonal_d1_candidate,
        "CoveredSeasonalPeriods": covered_periods,
        "MissingSeasonalPeriods": missing_periods,
        "CoverageWarning": " | ".join(warning_bits) if warning_bits else None,
    }


def build_statistical_candidate_specs(
    model_family: str,
    search_space: dict[str, Any],
    *,
    description: str,
    exog_mode: str,
    seasonal_period: int = 24,
    max_candidates: int = 8,
) -> list[dict[str, Any]]:
    if max_candidates <= 0:
        raise ValueError("max_candidates debe ser positivo.")
    if seasonal_period <= 1:
        raise ValueError("seasonal_period debe ser mayor que 1.")

    nonseasonal_orders = _ordered_nonseasonal_orders(search_space)
    if not nonseasonal_orders:
        nonseasonal_orders = [(1, 0, 0)]

    candidate_pairs: list[tuple[tuple[int, int, int], tuple[int, int, int, int]]] = []
    seasonal_periods = list(search_space.get("seasonal_periods", [seasonal_period]))
    if model_family == "SARIMA":
        seasonal_orders = _ordered_seasonal_orders(search_space, seasonal_periods=seasonal_periods)
        for seasonal_order in seasonal_orders:
            for order in nonseasonal_orders:
                candidate_pairs.append((order, seasonal_order))
        candidate_pairs = _balanced_sarima_candidate_pairs(
            candidate_pairs,
            seasonal_periods=seasonal_periods,
            max_candidates=max_candidates,
        )
    else:
        balanced_orders = _balanced_nonseasonal_orders(
            nonseasonal_orders,
            max_candidates=max_candidates,
        )
        candidate_pairs = [(order, (0, 0, 0, 0)) for order in balanced_orders]

    specs: list[dict[str, Any]] = []
    for rank, (order, seasonal_order) in enumerate(candidate_pairs[:max_candidates], start=1):
        specs.append(
            {
                "ModelFamily": model_family,
                "Description": description,
                "CandidateRank": rank,
                "order": order,
                "seasonal_order": seasonal_order,
                "exog_mode": exog_mode,
            }
        )
    return specs


def _default_ndiffs(values: Sequence[float], *, test: str, max_d: int) -> int:
    from pmdarima.arima import ndiffs

    return int(ndiffs(values, test=test, max_d=max_d))


def _default_nsdiffs(values: Sequence[float], *, m: int, test: str, max_D: int) -> int:
    from pmdarima.arima import nsdiffs

    return int(nsdiffs(values, m=m, test=test, max_D=max_D))


def _stationary_column_name(
    column: str,
    *,
    ndiff_count: int,
    nsdiff_count: int,
    seasonal_period: int,
) -> str:
    suffix = ""
    if ndiff_count:
        suffix += f"_d{ndiff_count}"
    if nsdiff_count:
        suffix += f"_D{nsdiff_count}_m{seasonal_period}"
    return f"{column}{suffix}" if suffix else f"{column}_d0"


def _apply_stationary_differences(
    series: pd.Series,
    *,
    ndiff_count: int,
    nsdiff_count: int,
    seasonal_period: int,
) -> pd.Series:
    transformed = pd.Series(series, dtype=float).copy()
    for _ in range(nsdiff_count):
        transformed = transformed.diff(seasonal_period)
    for _ in range(ndiff_count):
        transformed = transformed.diff()
    return transformed


def prepare_stationary_lagged_transfer_frame(
    frame: pd.DataFrame,
    *,
    train_frame: pd.DataFrame,
    y_col: str,
    x_cols: Sequence[str],
    lag_periods: Sequence[int] = (1, 24),
    ndiffs_test: str = "kpss",
    nsdiffs_test: str = "ocsb",
    seasonal_period: int = 24,
    use_seasonal: bool = False,
    max_ndiffs: int = 2,
    max_nsdiffs: int = 1,
    ndiffs_func: Any | None = None,
    nsdiffs_func: Any | None = None,
) -> dict[str, Any]:
    """Stationarize y and exogenous variables using train-only orders, then lag X.

    The differencing orders are estimated from ``train_frame`` only. The same
    orders are then applied to the full frame so validation/test rows use the
    identical transformation without letting future rows influence model
    selection.
    """

    if not x_cols:
        raise ValueError("x_cols debe contener al menos una variable explicativa.")
    if seasonal_period <= 1:
        raise ValueError("seasonal_period debe ser mayor que 1.")
    if any(lag <= 0 for lag in lag_periods):
        raise ValueError("lag_periods solo puede contener retardos positivos.")
    required_columns = [y_col, *x_cols]
    missing_columns = [column for column in required_columns if column not in frame.columns or column not in train_frame.columns]
    if missing_columns:
        raise ValueError(f"Faltan columnas para estacionarizar: {missing_columns}.")

    ndiffs_runner = ndiffs_func or _default_ndiffs
    nsdiffs_runner = nsdiffs_func or _default_nsdiffs
    transformed = frame.copy()
    transform_rows: list[dict[str, Any]] = []
    stationary_exog_columns: list[str] = []
    lagged_exog_columns: list[str] = []
    y_stationary_column = ""

    for variable in required_columns:
        train_values = pd.Series(train_frame[variable], dtype=float).dropna()
        if train_values.empty or train_values.nunique() <= 1:
            ndiff_count = 0
            nsdiff_count = 0
        else:
            ndiff_count = max(0, min(max_ndiffs, int(ndiffs_runner(train_values, test=ndiffs_test, max_d=max_ndiffs))))
            if use_seasonal and len(train_values) >= seasonal_period * 3:
                nsdiff_count = max(
                    0,
                    min(
                        max_nsdiffs,
                        int(
                            nsdiffs_runner(
                                train_values,
                                m=seasonal_period,
                                test=nsdiffs_test,
                                max_D=max_nsdiffs,
                            )
                        ),
                    ),
                )
            else:
                nsdiff_count = 0

        stationary_column = _stationary_column_name(
            variable,
            ndiff_count=ndiff_count,
            nsdiff_count=nsdiff_count,
            seasonal_period=seasonal_period,
        )
        transformed[stationary_column] = _apply_stationary_differences(
            transformed[variable],
            ndiff_count=ndiff_count,
            nsdiff_count=nsdiff_count,
            seasonal_period=seasonal_period,
        )
        role = "y" if variable == y_col else "exog"
        if role == "y":
            y_stationary_column = stationary_column
        else:
            stationary_exog_columns.append(stationary_column)
        transform_rows.append(
            {
                "variable": variable,
                "role": role,
                "ndiffs": ndiff_count,
                "nsdiffs": nsdiff_count,
                "test_usado": ndiffs_test,
                "seasonal_test_usado": nsdiffs_test if use_seasonal else "no_aplicado",
                "seasonal_period": seasonal_period if use_seasonal else None,
                "columna_transformada": stationary_column,
            }
        )

    for stationary_column in stationary_exog_columns:
        for lag in lag_periods:
            lagged_column = f"{stationary_column}_lag{lag}"
            transformed[lagged_column] = transformed[stationary_column].shift(lag)
            lagged_exog_columns.append(lagged_column)

    lag_rows = [
        {
            "variable_estacionaria": stationary_column,
            "lag": lag,
            "columna_retardada": f"{stationary_column}_lag{lag}",
            "leakage_control": f"y_t usa {stationary_column}_t-{lag}",
        }
        for stationary_column in stationary_exog_columns
        for lag in lag_periods
    ]

    return {
        "frame": transformed,
        "y_column": y_stationary_column,
        "stationary_exog_columns": stationary_exog_columns,
        "lagged_exog_columns": lagged_exog_columns,
        "transform_rows": transform_rows,
        "lag_rows": lag_rows,
        "ndiffs_test": ndiffs_test,
        "nsdiffs_test": nsdiffs_test if use_seasonal else "no_aplicado",
        "seasonal_period": seasonal_period,
        "use_seasonal": use_seasonal,
    }


def invert_stationary_prediction_values(
    transformed_values: Sequence[float],
    history_values: Sequence[float],
    *,
    ndiff_count: int,
    nsdiff_count: int = 0,
    seasonal_period: int = 24,
) -> list[float]:
    """Invert predictions produced after seasonal and non-seasonal differencing."""

    original_history = [float(value) for value in history_values]
    if len(original_history) < max(1, seasonal_period * nsdiff_count + ndiff_count):
        raise ValueError("history_values no contiene suficiente historial para invertir las diferencias.")

    seasonal_history = pd.Series(original_history, dtype=float)
    for _ in range(nsdiff_count):
        seasonal_history = seasonal_history.diff(seasonal_period)
    intermediate_history = seasonal_history.dropna().astype(float).tolist()
    if not intermediate_history:
        intermediate_history = original_history.copy()

    reconstructed: list[float] = []
    for raw_value in transformed_values:
        value = float(raw_value)
        for _ in range(ndiff_count):
            value = value + intermediate_history[-1]
            intermediate_history.append(value)
        if ndiff_count == 0:
            intermediate_history.append(value)
        original_value = value
        for _ in range(nsdiff_count):
            original_value = original_value + original_history[-seasonal_period]
        original_history.append(original_value)
        reconstructed.append(original_value)

    return reconstructed


def compare_joint_arimax_vs_residual_arma(
    frame: pd.DataFrame,
    *,
    y_col: str,
    x_cols: Sequence[str],
    max_rows: int = 240,
    test_rows: int = 48,
    max_p: int = 2,
    max_q: int = 2,
    ljungbox_lag: int = 10,
) -> dict[str, Any]:
    """Small R auto.arima(xreg) equivalent with d=0, D=0 and BIC.

    The first row is the relevant model for the notebook explanation:
    a regression on xreg whose errors follow an ARMA(p, q). The OLS rows are
    kept only as a pedagogical decomposition, not as the exact estimator used
    by auto.arima/SARIMAX.
    """

    if not x_cols:
        raise ValueError("x_cols debe contener al menos una variable explicativa.")
    if max_rows <= test_rows:
        raise ValueError("max_rows debe ser mayor que test_rows.")
    if test_rows < 3:
        raise ValueError("test_rows debe ser al menos 3.")
    if max_p < 0 or max_q < 0:
        raise ValueError("max_p y max_q no pueden ser negativos.")

    selection_ic = "bic"
    fixed_d = 0
    fixed_D = 0
    seasonal = False

    from pmdarima.arima import auto_arima
    from statsmodels.regression.linear_model import OLS
    from statsmodels.stats.diagnostic import acorr_ljungbox
    from statsmodels.tools.tools import add_constant
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    required_columns = [y_col, *x_cols]
    clean = frame.loc[:, required_columns].dropna().tail(max_rows).reset_index(drop=True)
    if len(clean) <= test_rows:
        raise ValueError("No hay filas suficientes tras limpiar nulos para crear train y test.")

    train = clean.iloc[:-test_rows].reset_index(drop=True)
    test = clean.iloc[-test_rows:].reset_index(drop=True)
    y_train = train[y_col].astype(float)
    y_test = test[y_col].astype(float)
    x_train = train[list(x_cols)].astype(float)
    x_test = test[list(x_cols)].astype(float)

    candidate_orders = [
        (p_value, fixed_d, q_value)
        for p_value in range(max_p + 1)
        for q_value in range(max_q + 1)
    ]

    def fit_sarimax(endog: pd.Series, *, exog: pd.DataFrame | None, trend: str, order: tuple[int, int, int]):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SARIMAX(
                endog,
                exog=exog,
                order=order,
                trend=trend,
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            return model.fit(disp=False, maxiter=100)

    def best_sarimax(endog: pd.Series, *, exog: pd.DataFrame | None, trend: str):
        fitted_candidates = []
        for order in candidate_orders:
            try:
                result = fit_sarimax(endog, exog=exog, trend=trend, order=order)
                information_value = float(result.bic)
                if math.isfinite(information_value):
                    fitted_candidates.append((information_value, order, result))
            except Exception:
                continue
        if not fitted_candidates:
            raise RuntimeError("No se pudo ajustar ningun candidato SARIMAX/ARMA en la prueba corta.")
        return min(fitted_candidates, key=lambda item: item[0])

    def metric_row(
        *,
        model_name: str,
        order: tuple[int, int, int] | None,
        aic: float | None,
        bic: float | None,
        predictions: Sequence[float],
        lectura: str,
    ) -> dict[str, Any]:
        predicted = pd.Series(predictions, dtype=float).reset_index(drop=True)
        errors = predicted - y_test.reset_index(drop=True)
        mae = float(errors.abs().mean())
        rmse = float(math.sqrt((errors**2).mean()))
        if len(errors) > 2:
            lag = min(ljungbox_lag, len(errors) - 1)
            try:
                lb_pvalue = float(acorr_ljungbox(errors, lags=[lag], return_df=True)["lb_pvalue"].iloc[0])
            except Exception:
                lb_pvalue = None
        else:
            lb_pvalue = None
        return {
            "Modelo": model_name,
            "OrdenARMA": str(order) if order is not None else "sin ARMA",
            "AIC": round(float(aic), 2) if aic is not None and math.isfinite(float(aic)) else None,
            "BIC": round(float(bic), 2) if bic is not None and math.isfinite(float(bic)) else None,
            "d": fixed_d,
            "D": fixed_D,
            "Seasonal": seasonal,
            "MAE": round(mae, 4),
            "RMSE": round(rmse, 4),
            "LjungBox_pvalue": round(lb_pvalue, 4) if lb_pvalue is not None else None,
            "Lectura": lectura,
        }

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        auto_arima_result = auto_arima(
            y_train,
            X=x_train,
            d=fixed_d,
            start_p=0,
            start_q=0,
            max_p=max_p,
            max_q=max_q,
            seasonal=seasonal,
            information_criterion=selection_ic,
            stepwise=False,
            suppress_warnings=True,
            error_action="ignore",
            with_intercept=True,
        )
    auto_arima_order = tuple(auto_arima_result.order)
    auto_arima_predictions = auto_arima_result.predict(n_periods=len(test), X=x_test)

    ols_train = add_constant(x_train, has_constant="add")
    ols_test = add_constant(x_test, has_constant="add")
    ols_result = OLS(y_train, ols_train).fit()
    ols_predictions = ols_result.predict(ols_test)
    ols_residuals = pd.Series(ols_result.resid, dtype=float).reset_index(drop=True)

    _, residual_order, residual_arma_result = best_sarimax(ols_residuals, exog=None, trend="n")
    residual_forecast = residual_arma_result.get_forecast(steps=len(test)).predicted_mean
    two_step_predictions = pd.Series(ols_predictions, dtype=float).reset_index(drop=True) + pd.Series(
        residual_forecast,
        dtype=float,
    ).reset_index(drop=True)

    rows = [
        metric_row(
            model_name="pmdarima.auto_arima(y, X=xreg): Regresion con errores ARMA",
            order=auto_arima_order,
            aic=float(auto_arima_result.aic()),
            bic=float(auto_arima_result.bic()),
            predictions=auto_arima_predictions,
            lectura="Funcion auto_arima probada directamente con X=xreg, d=0, seasonal=False e ic='bic'.",
        ),
        metric_row(
            model_name="OLS(y~x)",
            order=None,
            aic=float(ols_result.aic),
            bic=float(ols_result.bic),
            predictions=ols_predictions,
            lectura="Regresion lineal normal, sin corregir autocorrelacion del error.",
        ),
        metric_row(
            model_name="OLS(y~x) + ARMA(residuos), auxiliar",
            order=residual_order,
            aic=float(residual_arma_result.aic),
            bic=float(residual_arma_result.bic),
            predictions=two_step_predictions,
            lectura="Descomposicion pedagogica; no sustituye al ajuste conjunto de la primera fila.",
        ),
    ]
    comparison = pd.DataFrame(rows)

    joint_mae = float(comparison.loc[comparison["Modelo"].str.startswith("pmdarima.auto_arima"), "MAE"].iloc[0])
    two_step_mae = float(comparison.loc[comparison["Modelo"].str.startswith("OLS(y~x) + ARMA"), "MAE"].iloc[0])
    relative_gap = abs(joint_mae - two_step_mae) / max(abs(joint_mae), 1e-9)
    same_order = auto_arima_order == residual_order
    if relative_gap <= 0.10 and same_order:
        conclusion = (
            "En esta prueba corta se replica la idea de R: regresion con errores ARMA, "
            "con d=0, D=0, seasonal=False y seleccion por BIC. El ajuste conjunto y la "
            "descomposicion OLS + ARMA(residuos) dan una lectura parecida, asi que la "
            "exogena se interpreta como xreg contemporanea y no como funcion de "
            "transferencia dinamica."
        )
    else:
        conclusion = (
            "En esta prueba corta se replica la idea de R: regresion con errores ARMA, "
            "con d=0, D=0, seasonal=False y seleccion por BIC. La descomposicion "
            "OLS + ARMA(residuos) se muestra solo como apoyo didactico; el modelo que "
            "corresponde a auto.arima con xreg es el ajuste conjunto de la primera fila. "
            "Si se quisiera estudiar funcion de transferencia dinamica, el siguiente "
            "paso seria anadir retardos de las exogenas."
        )

    prediction_frame = pd.DataFrame(
        {
            "Actual": y_test.reset_index(drop=True),
            "auto_arima_y_xreg": pd.Series(auto_arima_predictions, dtype=float).reset_index(drop=True),
            "OLS_y_x": pd.Series(ols_predictions, dtype=float).reset_index(drop=True),
            "OLS_ARMA_residuos": two_step_predictions.reset_index(drop=True),
        }
    )
    auto_arima_params = auto_arima_result.params()
    joint_parameters = [
        {
            "Parametro": str(parameter_name),
            "Valor": round(float(parameter_value), 6),
        }
        for parameter_name, parameter_value in auto_arima_params.items()
    ]
    ols_parameters = [
        {
            "Parametro": str(parameter_name),
            "Valor": round(float(parameter_value), 6),
        }
        for parameter_name, parameter_value in ols_result.params.items()
    ]
    residual_arma_parameters = [
        {
            "Parametro": str(parameter_name),
            "Valor": round(float(parameter_value), 6),
        }
        for parameter_name, parameter_value in residual_arma_result.params.items()
    ]
    raw_summary_texts = {
        "auto_arima_y_xreg": auto_arima_result.summary().as_text(),
        "ols_y_xreg": ols_result.summary().as_text(),
        "arma_ols_residuals": residual_arma_result.summary().as_text(),
    }
    parameter_comparison = pd.DataFrame(
        [
            {
                "Bloque": "auto_arima(y, X=xreg)",
                "Parametro": row["Parametro"],
                "Valor": row["Valor"],
                "Lectura": "Regresores y ARMA del error estimados dentro de la misma funcion.",
            }
            for row in joint_parameters
        ]
        + [
            {
                "Bloque": "OLS + ARMA(residuos)",
                "Parametro": f"OLS:{row['Parametro']}",
                "Valor": row["Valor"],
                "Lectura": "Paso 1 manual: regresion lineal y = beta * x + error.",
            }
            for row in ols_parameters
        ]
        + [
            {
                "Bloque": "OLS + ARMA(residuos)",
                "Parametro": f"ARMA_residuos:{row['Parametro']}",
                "Valor": row["Valor"],
                "Lectura": "Paso 2 manual: ARMA aplicado a los residuos de la OLS.",
            }
            for row in residual_arma_parameters
        ]
    )
    equivalence_rows = [
        {
            "Comprobacion": "Funcion probada",
            "Resultado": "pmdarima.auto_arima(y, X=xreg)",
        },
        {
            "Comprobacion": "Orden elegido por auto_arima",
            "Resultado": str(auto_arima_order),
        },
        {
            "Comprobacion": "Orden ARMA sobre residuos OLS",
            "Resultado": str(residual_order),
        },
        {
            "Comprobacion": "Coinciden los ordenes?",
            "Resultado": "SI" if same_order else "NO",
        },
        {
            "Comprobacion": "Lectura",
            "Resultado": (
                "pmdarima.auto_arima con X=xreg ajusta una regresion con errores ARMA; "
                "la ruta OLS + ARMA(residuos) se muestra para comprobar la idea, pero no "
                "es una funcion de transferencia dinamica."
            ),
        },
    ]
    step_rows = [
        {
            "Paso": 1,
            "Operacion": "auto_arima con xreg",
            "Codigo": "auto_arima(y_train, X=x_train, d=0, max_p=2, max_q=2, seasonal=False, information_criterion='bic')",
            "Resultado": f"Orden {auto_arima_order}; parametros conjuntos de regresores y errores ARMA.",
        },
        {
            "Paso": 2,
            "Operacion": "regresion OLS",
            "Codigo": "ols_result = OLS(y_train, add_constant(x_train)).fit()",
            "Resultado": f"{len(ols_parameters)} coeficientes OLS estimados.",
        },
        {
            "Paso": 3,
            "Operacion": "residuos OLS",
            "Codigo": "ols_residuals = ols_result.resid",
            "Resultado": f"{len(ols_residuals)} residuos calculados; media={float(ols_residuals.mean()):.6f}.",
        },
        {
            "Paso": 4,
            "Operacion": "ARMA sobre residuos OLS",
            "Codigo": "residual_arma_result = best_sarimax(ols_residuals, exog=None, trend='n')",
            "Resultado": f"Orden {residual_order}; BIC={float(residual_arma_result.bic):.2f}.",
        },
        {
            "Paso": 5,
            "Operacion": "prediccion dos pasos",
            "Codigo": "two_step_predictions = ols_predictions + residual_forecast",
            "Resultado": "Se suma el forecast de la OLS y el forecast del ARMA de residuos.",
        },
    ]
    professor_summary_rows = [
        {
            "Pregunta": "Que se ha probado?",
            "Evidencia": "Se ejecuta directamente pmdarima.auto_arima(y_train, X=x_train) con d=0, seasonal=False y BIC.",
            "Lectura": "La comprobacion usa la funcion auto_arima con regresores externos, no una aproximacion inventada.",
        },
        {
            "Pregunta": "Que devuelve auto_arima?",
            "Evidencia": (
                "El mismo objeto contiene coeficientes de xreg "
                f"({', '.join(x_cols)}) y parametros ARMA del error; orden elegido {auto_arima_order}."
            ),
            "Lectura": "Esto es regresion con errores ARMA.",
        },
        {
            "Pregunta": "Que se hizo manualmente?",
            "Evidencia": (
                "Se ajusta OLS(y~x), se guardan sus residuos y se ajusta un ARMA "
                f"sobre esos residuos; orden elegido {residual_order}."
            ),
            "Lectura": "La ruta manual reproduce la idea en dos pasos.",
        },
        {
            "Pregunta": "Hay funcion de transferencia?",
            "Evidencia": "No se introducen retardos de xreg; solo entran las x contemporaneas.",
            "Lectura": "No hay funcion de transferencia dinamica en esta prueba.",
        },
    ]

    return {
        "comparison": comparison,
        "conclusion": conclusion,
        "prediction_frame": prediction_frame,
        "joint_parameters": joint_parameters,
        "ols_parameters": ols_parameters,
        "residual_arma_parameters": residual_arma_parameters,
        "raw_summary_texts": raw_summary_texts,
        "parameter_comparison": parameter_comparison,
        "equivalence_rows": equivalence_rows,
        "step_rows": step_rows,
        "professor_summary_rows": professor_summary_rows,
        "train_rows": len(train),
        "test_rows": len(test),
        "x_cols": list(x_cols),
        "selected_order": auto_arima_order,
        "auto_arima_order": auto_arima_order,
        "residual_order": residual_order,
        "selection_ic": selection_ic,
        "d": fixed_d,
        "D": fixed_D,
        "seasonal": seasonal,
        "max_p": max_p,
        "max_q": max_q,
        "r_equivalent_call": (
            "auto.arima(y, xreg=X, d=0, max.p=2, max.q=2, ic='bic', "
            "allowmean=TRUE, allowdrift=FALSE, seasonal=FALSE, "
            "stepwise=FALSE, approximation=FALSE)"
        ),
    }


def build_walk_forward_evaluation_windows(
    rows: Sequence[dict[str, Any]],
    *,
    time_key: str = "target_time_utc",
    initial_train_fraction: float = 0.70,
    horizon_hours: int = 24,
    step_hours: int = 24,
    retrain_frequency: str = "monthly",
) -> list[dict[str, Any]]:
    if not 0 < initial_train_fraction < 1:
        raise ValueError("initial_train_fraction debe estar en el intervalo (0, 1).")
    if horizon_hours <= 0 or step_hours <= 0:
        raise ValueError("horizon_hours y step_hours deben ser positivos.")
    if retrain_frequency != "monthly":
        raise ValueError("Solo se soporta retrain_frequency='monthly'.")

    sorted_rows = sorted(
        [dict(row) for row in rows if row.get(time_key)],
        key=lambda row: parse_iso_datetime(str(row[time_key])),
    )
    total_rows = len(sorted_rows)
    initial_train_rows = math.floor(total_rows * initial_train_fraction)
    if initial_train_rows <= 0:
        raise ValueError("La fraccion inicial deja el entrenamiento vacio.")
    if total_rows - initial_train_rows < horizon_hours:
        raise ValueError("No hay suficientes filas de test para un horizonte completo.")

    windows: list[dict[str, Any]] = []
    active_period: str | None = None
    active_train_end_index = initial_train_rows - 1
    retrain_index = 0

    test_start_index = initial_train_rows
    while test_start_index + horizon_hours <= total_rows:
        test_start_dt = parse_iso_datetime(str(sorted_rows[test_start_index][time_key]))
        period = f"{test_start_dt.year:04d}-{test_start_dt.month:02d}"
        if active_period is None or period != active_period:
            active_period = period
            active_train_end_index = test_start_index - 1
            retrain_index += 1

        test_end_index = test_start_index + horizon_hours - 1
        train_start_dt = parse_iso_datetime(str(sorted_rows[0][time_key]))
        train_end_dt = parse_iso_datetime(str(sorted_rows[active_train_end_index][time_key]))
        forecast_origin_dt = parse_iso_datetime(str(sorted_rows[test_start_index - 1][time_key]))
        test_end_dt = parse_iso_datetime(str(sorted_rows[test_end_index][time_key]))

        windows.append(
            {
                "WindowId": f"wf_{len(windows) + 1:04d}",
                "RetrainId": f"rt_{retrain_index:03d}",
                "RetrainPeriod": period,
                "RetrainFrequency": retrain_frequency,
                "InitialTrainFraction": initial_train_fraction,
                "HorizonHours": horizon_hours,
                "StepHours": step_hours,
                "TrainStartIndex": 0,
                "TrainEndIndex": active_train_end_index,
                "TestStartIndex": test_start_index,
                "TestEndIndex": test_end_index,
                "TrainRows": active_train_end_index + 1,
                "TestRows": horizon_hours,
                "TrainStartUTC": train_start_dt.isoformat(),
                "TrainEndUTC": train_end_dt.isoformat(),
                "ForecastOriginUTC": forecast_origin_dt.isoformat(),
                "TestStartUTC": test_start_dt.isoformat(),
                "TestEndUTC": test_end_dt.isoformat(),
            }
        )
        test_start_index += step_hours

    if not windows:
        raise ValueError("No se ha podido construir ninguna ventana walk-forward.")
    return windows


def select_walk_forward_test_rows(
    rows: Sequence[dict[str, Any]],
    windows: Sequence[dict[str, Any]],
    *,
    time_key: str = "target_time_utc",
) -> list[dict[str, Any]]:
    sorted_rows = sorted(
        [dict(row) for row in rows if row.get(time_key)],
        key=lambda row: parse_iso_datetime(str(row[time_key])),
    )
    selected_rows: list[dict[str, Any]] = []
    for window in windows:
        start_index = int(window["TestStartIndex"])
        end_index = int(window["TestEndIndex"])
        for row in sorted_rows[start_index : end_index + 1]:
            enriched = dict(row)
            enriched["EvaluationWindowId"] = window["WindowId"]
            enriched["RetrainId"] = window["RetrainId"]
            enriched["RetrainPeriod"] = window["RetrainPeriod"]
            enriched["ForecastOriginUTC"] = window["ForecastOriginUTC"]
            selected_rows.append(enriched)
    return selected_rows


def walk_forward_protocol_metadata(
    windows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    if not windows:
        raise ValueError("windows no puede estar vacio.")
    first = windows[0]
    return {
        "kind": "walk_forward_expanding",
        "initial_train_fraction": first["InitialTrainFraction"],
        "test_fraction": round(1.0 - float(first["InitialTrainFraction"]), 2),
        "horizon_hours": first["HorizonHours"],
        "step_hours": first["StepHours"],
        "retrain_frequency": first["RetrainFrequency"],
        "retrain_periods": len({window["RetrainId"] for window in windows}),
        "evaluation_windows": len(windows),
        "evaluation_rows": sum(int(window["TestRows"]) for window in windows),
        "first_forecast_origin_utc": first["ForecastOriginUTC"],
        "first_test_start_utc": first["TestStartUTC"],
        "last_test_end_utc": windows[-1]["TestEndUTC"],
    }


def iter_date_range(start_date: date, end_date: date) -> list[date]:
    if start_date > end_date:
        raise ValueError("start_date no puede ser posterior a end_date.")
    total_days = (end_date - start_date).days
    return [start_date + timedelta(days=offset) for offset in range(total_days + 1)]


def date_windows(
    start_date: date,
    end_date: date,
    *,
    chunk_days: int = 90,
    overlap_days: int = 0,
) -> list[tuple[date, date]]:
    if chunk_days <= 0:
        raise ValueError("chunk_days debe ser positivo.")
    if overlap_days < 0:
        raise ValueError("overlap_days no puede ser negativo.")
    if overlap_days >= chunk_days:
        raise ValueError("overlap_days debe ser menor que chunk_days.")
    windows: list[tuple[date, date]] = []
    current = start_date
    while current <= end_date:
        chunk_end = min(current + timedelta(days=chunk_days - 1), end_date)
        windows.append((current, chunk_end))
        if chunk_end >= end_date:
            break
        current = chunk_end + timedelta(days=1 - overlap_days)
    return windows


def request_bytes(
    url: str,
    *,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout_s: float = 60.0,
    retries: int = 3,
    backoff_s: float = 1.0,
) -> bytes:
    query = ""
    if params:
        query = urllib.parse.urlencode(params)
    request_url = url if not query else f"{url}?{query}"
    last_error: Exception | None = None

    for attempt in range(1, retries + 1):
        request = urllib.request.Request(request_url, headers=headers or {})
        try:
            with urllib.request.urlopen(request, timeout=timeout_s) as response:
                return response.read()
        except HTTPError as error:
            last_error = error
            if 400 <= error.code < 500 and error.code not in {408, 429}:
                raise
        except (TimeoutError, URLError) as error:
            last_error = error
        if attempt < retries:
            time.sleep(backoff_s * attempt)

    if last_error is None:
        raise RuntimeError(f"Fallo desconocido al descargar {request_url}.")
    raise last_error


def request_json(
    url: str,
    *,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout_s: float = 60.0,
    retries: int = 3,
) -> dict[str, Any]:
    last_error: Exception | None = None
    attempts = max(retries, 1)
    for attempt in range(1, attempts + 1):
        payload = request_bytes(
            url,
            params=params,
            headers=headers,
            timeout_s=timeout_s,
            retries=1,
        )
        try:
            return json.loads(payload)
        except json.JSONDecodeError as error:
            last_error = error
            if attempt < attempts:
                time.sleep(attempt)
    if last_error is None:
        raise RuntimeError(f"No se ha podido decodificar JSON desde {url}.")
    raise last_error


# ---------------------------------------------------------------------------
# Static study metadata and catalogs
# ---------------------------------------------------------------------------


ESIOS_SERIES: tuple[dict[str, str], ...] = (
    {"Indicador": "1295", "Serie": "solar_pv_real_peninsular", "Tipo": "real"},
    {"Indicador": "542", "Serie": "solar_pv_forecast", "Tipo": "forecast oficial ex-ante"},
    {"Indicador": "551", "Serie": "wind_real_peninsular", "Tipo": "real"},
    {"Indicador": "541", "Serie": "wind_forecast", "Tipo": "forecast oficial ex-ante"},
    {"Indicador": "1293", "Serie": "demand_real_peninsular", "Tipo": "real"},
    {"Indicador": "460", "Serie": "demand_forecast", "Tipo": "forecast oficial ex-ante"},
)

OPEN_METEO_HOURLY_VARIABLES: tuple[str, ...] = (
    "temperature_2m",
    "dew_point_2m",
    "wind_speed_10m",
    "wind_speed_100m",
    "precipitation",
    "surface_pressure",
    "cloud_cover",
    "shortwave_radiation",
)

DEPRECATED_OPEN_METEO_HOURLY_VARIABLES: tuple[str, ...] = (
    "wind_" + "direction_10m",
    "wind_" + "direction_100m",
)

MONTH_NAMES_ES: tuple[str, ...] = (
    "enero",
    "febrero",
    "marzo",
    "abril",
    "mayo",
    "junio",
    "julio",
    "agosto",
    "septiembre",
    "octubre",
    "noviembre",
    "diciembre",
)

WEEKDAY_NAMES_ES: tuple[str, ...] = (
    "lunes",
    "martes",
    "miercoles",
    "jueves",
    "viernes",
    "sabado",
    "domingo",
)

SERIES_SEMANTICS: dict[str, dict[str, str | int]] = {
    "solar_pv_real_peninsular": {
        "Target": "solar",
        "Familia": "real",
        "source_magnitude": "Potencia",
        "source_resolution_minutes": 5,
        "hourly_conversion_rule": "mean_subhourly_power_samples",
        "comparable_unit": "MW",
    },
    "solar_pv_forecast": {
        "Target": "solar",
        "Familia": "forecast_oficial",
        "source_magnitude": "Potencia",
        "source_resolution_minutes": 15,
        "hourly_conversion_rule": "mean_quarter_hour_power_samples",
        "comparable_unit": "MW",
    },
    "wind_real_peninsular": {
        "Target": "eolica",
        "Familia": "real",
        "source_magnitude": "Potencia",
        "source_resolution_minutes": 5,
        "hourly_conversion_rule": "mean_subhourly_power_samples",
        "comparable_unit": "MW",
    },
    "wind_forecast": {
        "Target": "eolica",
        "Familia": "forecast_oficial",
        "source_magnitude": "Potencia",
        "source_resolution_minutes": 15,
        "hourly_conversion_rule": "mean_quarter_hour_power_samples",
        "comparable_unit": "MW",
    },
    "demand_real_peninsular": {
        "Target": "demanda",
        "Familia": "real",
        "source_magnitude": "Potencia",
        "source_resolution_minutes": 5,
        "hourly_conversion_rule": "mean_subhourly_power_samples",
        "comparable_unit": "MW",
    },
    "demand_forecast": {
        "Target": "demanda",
        "Familia": "forecast_oficial",
        "source_magnitude": "Potencia",
        "source_resolution_minutes": 15,
        "hourly_conversion_rule": "mean_quarter_hour_power_samples",
        "comparable_unit": "MW",
    },
}


def parse_point_label(point: str) -> tuple[float, float]:
    lat_raw, lon_raw = point.split(",", 1)
    return float(lat_raw), float(lon_raw)


def weather_point_offsets(point: str) -> dict[str, float]:
    lat, lon = parse_point_label(point)
    north_shift = lat - 40.42
    east_shift = lon + 3.70
    coastal_exposure = max(0.0, abs(lon) - 1.50)
    southern_bonus = max(0.0, 40.00 - lat)

    return {
        "temperature": round((-0.95 * north_shift) + (0.15 * east_shift) + (0.10 * southern_bonus), 2),
        "dew_point": round((-0.60 * north_shift) + (0.08 * east_shift) + (0.06 * southern_bonus), 2),
        "wind": round((0.55 * north_shift) + (0.45 * coastal_exposure) - (0.12 * east_shift), 2),
        "pressure": round((-0.40 * north_shift) - (0.10 * east_shift), 2),
        "cloud": round((4.50 * north_shift) - (1.80 * east_shift) + (1.10 * coastal_exposure), 1),
    }


def cosine_latitude_weights(points: Sequence[str]) -> list[dict[str, str | float]]:
    raw_weights: list[float] = []
    parsed_points: list[tuple[str, float, float]] = []
    for point in points:
        lat, lon = parse_point_label(point)
        parsed_points.append((point.strip(), lat, lon))
        raw_weights.append(math.cos(math.radians(lat)))

    total = sum(raw_weights)
    normalized = [weight / total for weight in raw_weights]
    rows: list[dict[str, str | float]] = []
    for (label, lat, lon), weight in zip(parsed_points, normalized, strict=True):
        rows.append(
            {
                "Punto": label,
                "Latitud": lat,
                "Longitud": lon,
                "Peso": round(weight, 3),
            }
        )
    return rows


def build_source_overview_rows(settings: ProjectSettings) -> list[dict[str, str]]:
    return [
        {
            "Fuente": "ESIOS (REE)",
            "Rol": "Series objetivo y benchmarks oficiales",
            "Cobertura": f"{settings.training_start} a {settings.training_end}",
            "Notas": "Solar, eolica y demanda peninsular; real observado y forecast oficial en potencia.",
        },
        {
            "Fuente": "Open-Meteo single-runs",
            "Rol": "Predictores meteorologicos ex-ante",
            "Cobertura": f"{settings.training_start} a {settings.training_end}",
            "Notas": "Doce puntos peninsulares con sintesis espacial por coseno de latitud.",
        },
        {
            "Fuente": "OMIE",
            "Rol": "Precio horario del mercado diario",
            "Cobertura": "Uso analitico exclusivo en notebook 14",
            "Notas": "No interviene en el bloque principal de modelado base.",
        },
    ]


def build_open_meteo_rows(settings: ProjectSettings) -> list[dict[str, str]]:
    return [
        {
            "Endpoint": "https://single-runs-api.open-meteo.com/v1/forecast",
            "Variables hourly": ", ".join(OPEN_METEO_HOURLY_VARIABLES),
            "Puntos": "; ".join(settings.open_meteo_points),
            "Notas": "relative_humidity se deriva con Magnus; HDD/CDD se construyen en modelado.",
        }
    ]


def build_strategy_rows() -> list[dict[str, str]]:
    return [
        {
            "Target": "solar",
            "Estrategias": "directa y residual",
            "Comparacion final": "solar_directa y solar_residual",
        },
        {
            "Target": "eolica",
            "Estrategias": "directa y residual",
            "Comparacion final": "eolica_directa y eolica_residual",
        },
        {
            "Target": "demanda",
            "Estrategias": "directa y residual",
            "Comparacion final": "demanda_directa y demanda_residual",
        },
    ]


def build_temporal_contract_rows() -> list[dict[str, str]]:
    return [
        {
            "Fuente": "ESIOS real",
            "Resolucion": "5 min",
            "Contrato temporal": "Referencia observada peninsular que se agregara de forma segura en fases posteriores.",
            "Riesgo controlado": "Los metadatos de publicacion no reconstruyen vintages historicos perfectos.",
        },
        {
            "Fuente": "ESIOS forecast oficial",
            "Resolucion": "15 min",
            "Contrato temporal": "Benchmark ex-ante oficial por target agregado a frecuencia horaria.",
            "Riesgo controlado": "Se compara como baseline institucional, no como verdad observada.",
        },
        {
            "Fuente": "Open-Meteo single-runs",
            "Resolucion": "1 h",
            "Contrato temporal": "Run explicito e issue_time reproducible para predictores ex-ante.",
            "Riesgo controlado": "La sintesis espacial debe mantenerse estable y no depender del navegador.",
        },
        {
            "Fuente": "OMIE",
            "Resolucion": "1 h (o 15 min al origen)",
            "Contrato temporal": "Se normaliza a horario y se reserva para notebook 14.",
            "Riesgo controlado": "No mezclar precio con el bloque principal de modelado base.",
        },
    ]


def build_weather_feature_rows() -> list[dict[str, str]]:
    return [
        {
            "Variable": "relative_humidity",
            "Origen": "Derivada de temperature_2m y dew_point_2m",
            "Uso": "Apoyo descriptivo y feature meteorologica derivada.",
        },
        {
            "Variable": "hdd_forecast",
            "Origen": "max(0, 18 - temperature_2m)",
            "Uso": "Proxy ex-ante de demanda de calefaccion.",
        },
        {
            "Variable": "cdd_forecast",
            "Origen": "max(0, temperature_2m - 22)",
            "Uso": "Proxy ex-ante de demanda de refrigeracion.",
        },
    ]


def build_scope_limit_rows() -> list[dict[str, str]]:
    return [
        {
            "Decision": "BESS fuera del cuerpo principal",
            "Justificacion": "Se reserva para trabajo futuro por mejora insuficiente en duck curve.",
        },
        {
            "Decision": "OMIE solo en notebook 14",
            "Justificacion": "Precio entra en analitica final de demanda residual, no en todos los modelos.",
        },
        {
            "Decision": "No usar curtailment como resultado principal",
            "Justificacion": "No es defendible con los datos disponibles como magnitud principal del TFG.",
        },
    ]


def build_modeling_family_rows() -> list[dict[str, str]]:
    return [
        {"Familia": "Baselines", "Contenido": "Persistencia diaria, semanal y forecast oficial."},
        {"Familia": "Estadisticos", "Contenido": "ARIMA, SARIMA y ARX segun disponibilidad de exogenas."},
        {"Familia": "Prophet", "Contenido": "Familia obligatoria para solar, eolica y demanda."},
        {"Familia": "Boosting", "Contenido": "LightGBM como opcion preferente de boosting tabular."},
        {"Familia": "Secuenciales", "Contenido": "LSTM con PyTorch como modelo secuencial principal."},
        {"Familia": "Hibridos", "Contenido": "LightGBM+LSTM, ARIMA+LightGBM y Prophet+LightGBM."},
    ]


def build_derived_analytics_rows() -> list[dict[str, str]]:
    return [
        {
            "Magnitud": "net load",
            "Rol": "Magnitud derivada central del bloque analitico final.",
        },
        {
            "Magnitud": "porcentaje de demanda cubierto por energia solar y eolica",
            "Rol": "Indicador de cobertura parcial y defendible con los datos disponibles.",
        },
        {
            "Magnitud": "duck curve",
            "Rol": "Representacion visual de perfiles horarios y del valle/rampla de demanda neta.",
        },
        {
            "Magnitud": "relacion entre demanda residual y precio",
            "Rol": "Analisis especifico del notebook 14 con lectura por hora y estacion.",
        },
    ]


# ---------------------------------------------------------------------------
# Shared datetime, weather and table-validation helpers
# ---------------------------------------------------------------------------


def parse_iso_datetime(value: str) -> datetime:
    normalized = value.strip().replace("Z", "+00:00")
    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None:
        raise ValueError(f"Timestamp sin timezone explicita: {value}")
    return parsed


def _last_weekday_of_month(year: int, month: int, weekday: int) -> date:
    if month == 12:
        next_month = date(year + 1, 1, 1)
    else:
        next_month = date(year, month + 1, 1)
    current = next_month - timedelta(days=1)
    while current.weekday() != weekday:
        current -= timedelta(days=1)
    return current


def _europe_madrid_is_dst_utc(value: datetime) -> bool:
    utc_value = value.astimezone(timezone.utc)
    year = utc_value.year
    dst_start_utc = datetime.combine(
        _last_weekday_of_month(year, 3, 6),
        datetime.min.time(),
        tzinfo=timezone.utc,
    ).replace(hour=1)
    dst_end_utc = datetime.combine(
        _last_weekday_of_month(year, 10, 6),
        datetime.min.time(),
        tzinfo=timezone.utc,
    ).replace(hour=1)
    return dst_start_utc <= utc_value < dst_end_utc


def _europe_madrid_tzinfo_for_utc(value: datetime) -> timezone:
    is_dst = _europe_madrid_is_dst_utc(value)
    offset_hours = 2 if is_dst else 1
    return timezone(
        timedelta(hours=offset_hours),
        name="CEST" if is_dst else "CET",
    )


def _europe_madrid_tzinfo_for_local(value: datetime) -> timezone:
    if value.tzinfo is not None:
        raise ValueError("Se esperaba un datetime naive para localizar Europe/Madrid.")

    dst_start = _last_weekday_of_month(value.year, 3, 6)
    dst_end = _last_weekday_of_month(value.year, 10, 6)

    if value.date() < dst_start or value.date() > dst_end:
        offset_hours = 1
        is_dst = False
    elif dst_start < value.date() < dst_end:
        offset_hours = 2
        is_dst = True
    elif value.date() == dst_start:
        offset_hours = 2 if value.hour >= 3 else 1
        is_dst = value.hour >= 3
    else:
        offset_hours = 2 if value.hour < 3 else 1
        is_dst = value.hour < 3

    return timezone(
        timedelta(hours=offset_hours),
        name="CEST" if is_dst else "CET",
    )


def resolve_timezone(timezone_name: str, *, reference_utc: datetime | None = None) -> timezone:
    try:
        return ZoneInfo(timezone_name)
    except ZoneInfoNotFoundError:
        if timezone_name == "UTC":
            return timezone.utc
        if timezone_name != "Europe/Madrid" or reference_utc is None:
            raise
        return _europe_madrid_tzinfo_for_utc(reference_utc)


def localize_datetime(value: datetime, timezone_name: str) -> datetime:
    if value.tzinfo is not None:
        raise ValueError("Se esperaba un datetime naive.")
    try:
        return value.replace(tzinfo=ZoneInfo(timezone_name))
    except ZoneInfoNotFoundError:
        if timezone_name == "UTC":
            return value.replace(tzinfo=timezone.utc)
        if timezone_name != "Europe/Madrid":
            raise
        return value.replace(tzinfo=_europe_madrid_tzinfo_for_local(value))


def to_timezone_datetime(value: str | datetime, timezone_name: str) -> datetime:
    parsed = parse_iso_datetime(value) if isinstance(value, str) else value
    if parsed.tzinfo is None:
        raise ValueError("Datetime sin timezone explicita.")
    if timezone_name == "UTC":
        return parsed.astimezone(timezone.utc)
    return parsed.astimezone(
        resolve_timezone(
            timezone_name,
            reference_utc=parsed.astimezone(timezone.utc),
        )
    )


def to_timezone_iso(value: str | datetime, timezone_name: str) -> str:
    return to_timezone_datetime(value, timezone_name).isoformat()


def to_utc_iso(value: str | datetime) -> str:
    parsed = parse_iso_datetime(value) if isinstance(value, str) else value
    if parsed.tzinfo is None:
        raise ValueError("Datetime sin timezone explicita.")
    return parsed.astimezone(timezone.utc).isoformat()


def derive_relative_humidity(temperature_c: float, dew_point_c: float) -> float:
    a = 17.625
    b = 243.04
    gamma_t = (a * temperature_c) / (b + temperature_c)
    gamma_td = (a * dew_point_c) / (b + dew_point_c)
    return round(100 * math.exp(gamma_td - gamma_t), 2)


def clip_physical_range(
    value: float,
    *,
    lower: float | None = None,
    upper: float | None = None,
) -> float:
    clipped = value
    if lower is not None and clipped < lower:
        clipped = lower
    if upper is not None and clipped > upper:
        clipped = upper
    return clipped


def sanitize_weather_measurements(measurements: dict[str, float]) -> tuple[dict[str, float], int]:
    cleaned = dict(measurements)
    clipped_count = 0
    bounded_fields: dict[str, tuple[float | None, float | None]] = {
        "wind_speed_10m": (0.0, None),
        "wind_speed_100m": (0.0, None),
        "precipitation": (0.0, None),
        "cloud_cover": (0.0, 100.0),
        "shortwave_radiation": (0.0, None),
    }
    for field, (lower, upper) in bounded_fields.items():
        raw_value = cleaned[field]
        clipped_value = clip_physical_range(raw_value, lower=lower, upper=upper)
        if clipped_value != raw_value:
            clipped_count += 1
        cleaned[field] = clipped_value

    if cleaned["dew_point_2m"] > cleaned["temperature_2m"]:
        cleaned["dew_point_2m"] = cleaned["temperature_2m"]
        clipped_count += 1

    return cleaned, clipped_count


def mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("mean requiere al menos un valor.")
    return round(sum(values) / len(values), 2)


def dedupe_rows(
    rows: Sequence[dict[str, Any]],
    *,
    key_fields: Sequence[str],
) -> tuple[list[dict[str, Any]], int]:
    seen: set[tuple[str, ...]] = set()
    unique_rows: list[dict[str, Any]] = []
    duplicate_count = 0
    for row in rows:
        key = tuple(str(row.get(field, "")).strip() for field in key_fields)
        if key in seen:
            duplicate_count += 1
            continue
        seen.add(key)
        unique_rows.append(dict(row))
    return unique_rows, duplicate_count


def floor_to_hour_iso(value: str | datetime) -> str:
    parsed = parse_iso_datetime(value) if isinstance(value, str) else value
    if parsed.tzinfo is None:
        raise ValueError("Datetime sin timezone explicita.")
    return parsed.astimezone(timezone.utc).replace(
        minute=0,
        second=0,
        microsecond=0,
    ).isoformat()


def infer_esios_issue_time_utc(
    valid_time_utc: str,
    family: str,
    *,
    timezone_name: str = "Europe/Madrid",
) -> str:
    if family == "real":
        return "observado"
    if family != "forecast_oficial":
        raise ValueError(f"Familia ESIOS no soportada: {family}")

    localized = to_timezone_datetime(valid_time_utc, timezone_name)
    anchor_day = localized.date() - timedelta(days=1)
    anchor_local_naive = localized.replace(
        year=anchor_day.year,
        month=anchor_day.month,
        day=anchor_day.day,
        hour=12,
        minute=0,
        second=0,
        microsecond=0,
        tzinfo=None,
    )
    anchor = localize_datetime(anchor_local_naive, timezone_name)
    return anchor.astimezone(timezone.utc).isoformat()


def normalize_esios_magnitude_name(value: Any) -> str:
    if value is None:
        return ""
    normalized = (
        unicodedata.normalize("NFKD", str(value).strip())
        .encode("ascii", "ignore")
        .decode("ascii")
        .lower()
    )
    replacements = {
        "energía": "Energia",
        "energia": "Energia",
        "potencia": "Potencia",
    }
    return replacements.get(normalized, str(value).strip())


def extract_esios_indicator_magnitude(payload: dict[str, Any]) -> str:
    indicator = payload.get("indicator", {})
    raw_magnitude = indicator.get("magnitud")
    if isinstance(raw_magnitude, list) and raw_magnitude:
        first = raw_magnitude[0]
        if isinstance(first, dict):
            candidate = first.get("name") or first.get("descripcion") or first.get("short_name")
            return normalize_esios_magnitude_name(candidate)
        return normalize_esios_magnitude_name(first)
    if isinstance(raw_magnitude, dict):
        candidate = raw_magnitude.get("name") or raw_magnitude.get("descripcion") or raw_magnitude.get("short_name")
        return normalize_esios_magnitude_name(candidate)
    return normalize_esios_magnitude_name(raw_magnitude)


def expected_energy_raw_rows_per_hour(family: str) -> int:
    return 12 if family == "real" else 4


def aggregate_energy_hourly_bucket(
    bucket_values: Sequence[float],
    *,
    hourly_conversion_rule: str,
) -> tuple[float, str]:
    if hourly_conversion_rule in {
        "mean_subhourly_power_samples",
        "mean_quarter_hour_power_samples",
    }:
        return (mean(bucket_values), "media_horaria")
    raise ValueError(f"Regla de conversion horaria no soportada: {hourly_conversion_rule}")


def extract_esios_raw_rows(
    payload: dict[str, Any],
    *,
    logical_name: str,
    timezone_name: str = "Europe/Madrid",
) -> list[dict[str, Any]]:
    semantics = SERIES_SEMANTICS[logical_name]
    source_magnitude = extract_esios_indicator_magnitude(payload) or str(semantics["source_magnitude"])
    values = payload.get("indicator", {}).get("values", [])
    rows: list[dict[str, Any]] = []
    for item in values:
        raw_timestamp = item.get("datetime_utc") or item.get("tz_time") or item.get("datetime")
        value = item.get("value")
        if raw_timestamp is None or value is None:
            continue
        raw_timestamp_utc = to_utc_iso(raw_timestamp)
        rows.append(
            {
                "Serie": logical_name,
                "Target": semantics["Target"],
                "Familia": semantics["Familia"],
                "source_magnitude": source_magnitude,
                "source_resolution_minutes": str(semantics["source_resolution_minutes"]),
                "hourly_conversion_rule": semantics["hourly_conversion_rule"],
                "comparable_unit": semantics["comparable_unit"],
                "raw_timestamp": raw_timestamp_utc,
                "issue_time": infer_esios_issue_time_utc(
                    raw_timestamp_utc,
                    str(semantics["Familia"]),
                    timezone_name=timezone_name,
                ),
                "value": str(value),
                "unit": str(semantics["comparable_unit"]),
            }
        )
    return rows


def normalize_open_meteo_hour(value: str) -> str:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).isoformat()


def extract_open_meteo_raw_rows(
    payload: dict[str, Any],
    *,
    point_label: str,
    requested_run_utc: str,
    keep_date_utc: str,
) -> tuple[list[dict[str, Any]], int]:
    hourly = payload.get("hourly", {})
    times = hourly.get("time", [])
    numeric_fields = [
        "temperature_2m",
        "dew_point_2m",
        "wind_speed_10m",
        "wind_speed_100m",
        "precipitation",
        "surface_pressure",
        "cloud_cover",
        "shortwave_radiation",
    ]
    rows: list[dict[str, Any]] = []
    dropped_missing = 0
    for idx, time_value in enumerate(times):
        valid_time_utc = normalize_open_meteo_hour(time_value)
        if valid_time_utc[:10] != keep_date_utc:
            continue
        values: dict[str, float] = {}
        missing_required = False
        for field in numeric_fields:
            series = hourly.get(field, [])
            field_value = series[idx] if idx < len(series) else None
            if field_value is None:
                missing_required = True
                break
            values[field] = float(field_value)
        if missing_required:
            dropped_missing += 1
            continue
        rows.append(
            {
                "Punto": point_label,
                "run_time": requested_run_utc,
                "valid_time": valid_time_utc,
                **values,
            }
        )
    return rows, dropped_missing


def extract_open_meteo_historical_rows(
    payload: dict[str, Any],
    *,
    point_label: str,
    weather_run_hour: str = "00:00",
) -> tuple[list[dict[str, Any]], int]:
    hourly = payload.get("hourly", {})
    times = hourly.get("time", [])
    numeric_fields = [
        "temperature_2m",
        "dew_point_2m",
        "wind_speed_10m",
        "wind_speed_100m",
        "precipitation",
        "surface_pressure",
        "cloud_cover",
        "shortwave_radiation",
    ]
    rows: list[dict[str, Any]] = []
    dropped_missing = 0
    run_hour = weather_run_hour if len(weather_run_hour) == 5 else weather_run_hour[:5]
    for idx, time_value in enumerate(times):
        valid_time_utc = normalize_open_meteo_hour(time_value)
        values: dict[str, float] = {}
        missing_required = False
        for field in numeric_fields:
            series = hourly.get(field, [])
            field_value = series[idx] if idx < len(series) else None
            if field_value is None:
                missing_required = True
                break
            values[field] = float(field_value)
        if missing_required:
            dropped_missing += 1
            continue

        run_time_utc = f"{valid_time_utc[:10]}T{run_hour}:00+00:00"
        rows.append(
            {
                "Punto": point_label,
                "run_time": run_time_utc,
                "valid_time": valid_time_utc,
                **values,
            }
        )
    return rows, dropped_missing


def records_shape(records: Sequence[dict[str, Any]]) -> tuple[int, int]:
    if not records:
        return (0, 0)
    return (len(records), len(records[0]))


def build_records_profile_rows(records: Sequence[dict[str, Any]]) -> list[dict[str, str]]:
    if not records:
        return [{"Columna": "—", "Tipo inferido": "sin filas"}]

    rows: list[dict[str, str]] = []
    for column in records[0]:
        types = {
            type(record.get(column)).__name__
            for record in records
            if record.get(column) is not None
        }
        rows.append(
            {
                "Columna": column,
                "Tipo inferido": ", ".join(sorted(types)) if types else "NoneType",
            }
        )
    return rows


def season_from_month(month: int) -> str:
    if month in (12, 1, 2):
        return "invierno"
    if month in (3, 4, 5):
        return "primavera"
    if month in (6, 7, 8):
        return "verano"
    return "otono"


def peninsular_calendar_features(
    value: str | datetime,
    *,
    timezone_name: str = "Europe/Madrid",
) -> dict[str, Any]:
    localized = to_timezone_datetime(value, timezone_name)
    month = localized.month
    weekday = localized.weekday()
    return {
        "date_peninsular": localized.date().isoformat(),
        "hour_local": localized.hour,
        "weekday_index": weekday,
        "weekday_name": WEEKDAY_NAMES_ES[weekday],
        "month": month,
        "month_name": MONTH_NAMES_ES[month - 1],
        "season": season_from_month(month),
        "is_weekend": weekday >= 5,
        "is_daylight_hour": 7 <= localized.hour <= 20,
    }


def build_joint_hourly_dataset(
    series_rows: Sequence[dict[str, Any]],
    weather_rows: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_time: dict[str, dict[str, Any]] = {}
    for row in weather_rows:
        key = row["valid_time_utc"]
        by_time[key] = {
            "valid_time_utc": row["valid_time_utc"],
            "valid_time_peninsular": row["valid_time_peninsular"],
            "run_time_utc": row["run_time_utc"],
            "temperature_2m": row["temperature_2m"],
            "dew_point_2m": row["dew_point_2m"],
            "wind_speed_10m": row["wind_speed_10m"],
            "wind_speed_100m": row["wind_speed_100m"],
            "precipitation": row["precipitation"],
            "surface_pressure": row["surface_pressure"],
            "cloud_cover": row["cloud_cover"],
            "shortwave_radiation": row["shortwave_radiation"],
            "relative_humidity": row["relative_humidity"],
        }

    for row in series_rows:
        key = row["valid_time_utc"]
        current = by_time.setdefault(
            key,
            {
                "valid_time_utc": row["valid_time_utc"],
                "valid_time_peninsular": row["valid_time_peninsular"],
                "run_time_utc": row["issue_time_utc"],
            },
        )
        current[f"{row['Serie']}_mw"] = row["value_mw"]

    ordered_rows = sorted(by_time.values(), key=lambda record: record["valid_time_utc"])
    for row in ordered_rows:
        row.update(
            peninsular_calendar_features(
                row["valid_time_peninsular"],
                timezone_name="Europe/Madrid",
            )
        )
    return ordered_rows


def standardize_energy_rows(
    rows: Sequence[dict[str, Any]],
    settings: ProjectSettings,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    deduped_rows, duplicate_count = dedupe_rows(
        rows,
        key_fields=("Serie", "Target", "Familia", "raw_timestamp", "issue_time", "value"),
    )
    grouped: dict[tuple[str, str, str, str], list[float]] = {}
    metadata_by_key: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    energy_physical_clip_count = 0
    source_magnitude_mismatches = 0
    source_resolution_mismatches = 0

    for row in deduped_rows:
        expected_semantics = SERIES_SEMANTICS[str(row["Serie"])]
        if normalize_esios_magnitude_name(row.get("source_magnitude")) != normalize_esios_magnitude_name(
            expected_semantics["source_magnitude"]
        ):
            source_magnitude_mismatches += 1
        if int(str(row.get("source_resolution_minutes", 0))) != int(expected_semantics["source_resolution_minutes"]):
            source_resolution_mismatches += 1
        bucket_utc = floor_to_hour_iso(str(row["raw_timestamp"]))
        group_key = (
            str(row["Serie"]),
            str(row["Target"]),
            str(row["Familia"]),
            bucket_utc,
        )
        grouped.setdefault(group_key, []).append(float(str(row["value"]).strip()))
        metadata_by_key[group_key] = row

    clean_rows: list[dict[str, Any]] = []
    for group_key in sorted(grouped):
        serie, target, familia, valid_time_utc = group_key
        source_row = metadata_by_key[group_key]
        bucket_values = grouped[group_key]
        issue_time_utc = (
            "observado"
            if source_row["issue_time"] == "observado"
            else to_utc_iso(str(source_row["issue_time"]))
        )
        hourly_conversion_rule = str(source_row["hourly_conversion_rule"])
        source_magnitude = normalize_esios_magnitude_name(source_row.get("source_magnitude"))
        value_mw, aggregation_rule = aggregate_energy_hourly_bucket(
            bucket_values,
            hourly_conversion_rule=hourly_conversion_rule,
        )
        if value_mw < 0:
            value_mw = 0.0
            aggregation_rule = "recorte_fisico_no_negativo"
            energy_physical_clip_count += 1
        clean_rows.append(
            {
                "Serie": serie,
                "Target": target,
                "Familia": familia,
                "valid_time_utc": valid_time_utc,
                "valid_time_peninsular": to_timezone_iso(
                    valid_time_utc,
                    settings.peninsular_timezone,
                ),
                "issue_time_utc": issue_time_utc,
                "source_magnitude": source_magnitude,
                "source_resolution_minutes": int(source_row["source_resolution_minutes"]),
                "hourly_conversion_rule": hourly_conversion_rule,
                "comparable_unit": str(source_row["comparable_unit"]),
                "resolution_minutes": 60,
                "aggregation_rule": aggregation_rule,
                "value_mw": value_mw,
                "n_raw_rows": len(bucket_values),
            }
        )

    quality_rows = [
        {"Bloque": "energia", "Indicador": "filas raw", "Valor": str(len(rows))},
        {
            "Bloque": "energia",
            "Indicador": "duplicados eliminados",
            "Valor": str(duplicate_count),
        },
        {
            "Bloque": "energia",
            "Indicador": "filas limpias horarias",
            "Valor": str(len(clean_rows)),
        },
        {
            "Bloque": "energia",
            "Indicador": "filas raw con magnitud fuente inesperada",
            "Valor": str(source_magnitude_mismatches),
        },
        {
            "Bloque": "energia",
            "Indicador": "filas raw con resolucion fuente inesperada",
            "Valor": str(source_resolution_mismatches),
        },
        {
            "Bloque": "energia",
            "Indicador": "recortes fisicos energia aplicados",
            "Valor": str(energy_physical_clip_count),
        },
    ]
    return clean_rows, quality_rows


def standardize_weather_rows(
    rows: Sequence[dict[str, Any]],
    settings: ProjectSettings,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    deduped_rows, duplicate_count = dedupe_rows(
        rows,
        key_fields=("Punto", "run_time", "valid_time", "temperature_2m", "dew_point_2m"),
    )
    point_rows: list[dict[str, Any]] = []
    physical_clip_count = 0
    numeric_fields = [
        "temperature_2m",
        "dew_point_2m",
        "wind_speed_10m",
        "wind_speed_100m",
        "precipitation",
        "surface_pressure",
        "cloud_cover",
        "shortwave_radiation",
    ]
    for row in deduped_rows:
        cleaned = {
            "Punto": row["Punto"],
            "run_time_utc": to_utc_iso(str(row["run_time"])),
            "valid_time_utc": to_utc_iso(str(row["valid_time"])),
            "valid_time_peninsular": to_timezone_iso(
                str(row["valid_time"]),
                settings.peninsular_timezone,
            ),
        }
        measurements = {}
        for field in numeric_fields:
            measurements[field] = float(str(row[field]).strip())
        measurements, row_clip_count = sanitize_weather_measurements(measurements)
        cleaned.update(measurements)
        physical_clip_count += row_clip_count
        cleaned["relative_humidity"] = clip_physical_range(
            derive_relative_humidity(
                cleaned["temperature_2m"],
                cleaned["dew_point_2m"],
            ),
            lower=0.0,
            upper=100.0,
        )
        point_rows.append(cleaned)

    weights = {
        row["Punto"]: float(row["Peso"])
        for row in cosine_latitude_weights(settings.open_meteo_points)
    }
    aggregated_fields = [
        "temperature_2m",
        "dew_point_2m",
        "wind_speed_10m",
        "wind_speed_100m",
        "precipitation",
        "surface_pressure",
        "cloud_cover",
        "shortwave_radiation",
        "relative_humidity",
    ]
    buckets: dict[str, list[dict[str, Any]]] = {}
    for row in point_rows:
        buckets.setdefault(str(row["valid_time_utc"]), []).append(row)

    peninsular_rows: list[dict[str, Any]] = []
    for valid_time_utc in sorted(buckets):
        bucket = buckets[valid_time_utc]
        available_weight = sum(weights[row["Punto"]] for row in bucket)
        if available_weight <= 0:
            continue
        aggregated = {
            "run_time_utc": min(row["run_time_utc"] for row in bucket),
            "valid_time_utc": valid_time_utc,
            "valid_time_peninsular": to_timezone_iso(
                valid_time_utc,
                settings.peninsular_timezone,
            ),
            "aggregation_rule": "media_ponderada_coseno_latitud",
            "n_points": len(bucket),
        }
        for field in aggregated_fields:
            aggregated[field] = round(
                sum(
                    row[field] * (weights[row["Punto"]] / available_weight)
                    for row in bucket
                ),
                2,
            )
        peninsular_rows.append(aggregated)

    quality_rows = [
        {"Bloque": "weather", "Indicador": "filas raw", "Valor": str(len(rows))},
        {
            "Bloque": "weather",
            "Indicador": "duplicados eliminados",
            "Valor": str(duplicate_count),
        },
        {
            "Bloque": "weather",
            "Indicador": "filas limpias por punto",
            "Valor": str(len(point_rows)),
        },
        {
            "Bloque": "weather",
            "Indicador": "filas agregadas peninsulares",
            "Valor": str(len(peninsular_rows)),
        },
        {
            "Bloque": "weather",
            "Indicador": "recortes fisicos aplicados",
            "Valor": str(physical_clip_count),
        },
    ]
    return point_rows, peninsular_rows, quality_rows


def duplicate_count(
    rows: Sequence[dict[str, Any]],
    *,
    key_fields: Sequence[str],
) -> int:
    _, duplicates = dedupe_rows(rows, key_fields=key_fields)
    return duplicates


def build_ingestion_validation_rows(
    energy_clean_rows: Sequence[dict[str, Any]],
    weather_point_rows: Sequence[dict[str, Any]],
    weather_peninsular_rows: Sequence[dict[str, Any]],
    *,
    expected_points: int,
) -> list[dict[str, str]]:
    energy_by_series: dict[str, list[dict[str, Any]]] = {}
    for row in energy_clean_rows:
        energy_by_series.setdefault(str(row["Serie"]), []).append(row)

    energy_expected_raw_rows = 0
    energy_unexpected_raw_rows_total = 0
    energy_unexpected_raw_rows = 0
    energy_boundary_partial_rows = 0
    series_boundary_hours = {
        serie: {
            min(item["valid_time_utc"] for item in group_rows),
            max(item["valid_time_utc"] for item in group_rows),
        }
        for serie, group_rows in energy_by_series.items()
    }

    def is_boundary_partial(row: dict[str, Any], expected: int) -> bool:
        observed = int(row["n_raw_rows"])
        return observed != expected and row["valid_time_utc"] in series_boundary_hours[str(row["Serie"])]

    for row in energy_clean_rows:
        expected = expected_energy_raw_rows_per_hour(str(row["Familia"]))
        if int(row["n_raw_rows"]) == expected:
            energy_expected_raw_rows += 1
        else:
            energy_unexpected_raw_rows_total += 1
            if is_boundary_partial(row, expected):
                energy_boundary_partial_rows += 1
                continue
            energy_unexpected_raw_rows += 1

    energy_common_support = set.intersection(
        *[
            {row["valid_time_utc"] for row in group_rows}
            for group_rows in energy_by_series.values()
        ]
    ) if energy_by_series else set()

    weather_horizons = [
        round(
            (
                parse_iso_datetime(row["valid_time_utc"])
                - parse_iso_datetime(row["run_time_utc"])
            ).total_seconds() / 3600,
            2,
        )
        for row in weather_point_rows
    ]
    weather_common_support = {row["valid_time_utc"] for row in weather_peninsular_rows}
    shared_support = energy_common_support & weather_common_support

    humidity_out_of_range = sum(
        1
        for row in weather_point_rows
        if float(row["relative_humidity"]) < 0 or float(row["relative_humidity"]) > 100
    )
    negative_radiation = sum(
        1 for row in weather_point_rows if float(row["shortwave_radiation"]) < 0
    )
    invalid_cloud_cover = sum(
        1
        for row in weather_point_rows
        if float(row["cloud_cover"]) < 0 or float(row["cloud_cover"]) > 100
    )
    energy_magnitude_mismatches = sum(
        1
        for row in energy_clean_rows
        if normalize_esios_magnitude_name(row.get("source_magnitude"))
        != normalize_esios_magnitude_name(SERIES_SEMANTICS[str(row["Serie"])]["source_magnitude"])
    )
    energy_resolution_mismatches = sum(
        1
        for row in energy_clean_rows
        if int(row.get("source_resolution_minutes", 0))
        != int(SERIES_SEMANTICS[str(row["Serie"])]["source_resolution_minutes"])
    )
    energy_negative_values = sum(
        1 for row in energy_clean_rows if float(row["value_mw"]) < 0
    )
    min_points = min((int(row["n_points"]) for row in weather_peninsular_rows), default=0)
    max_points = max((int(row["n_points"]) for row in weather_peninsular_rows), default=0)

    return [
        {
            "Bloque": "validacion",
            "Indicador": "series energeticas distintas",
            "Valor": str(len(energy_by_series)),
        },
        {
            "Bloque": "validacion",
            "Indicador": "filas energia con n_raw_rows esperado",
            "Valor": str(energy_expected_raw_rows),
        },
        {
            "Bloque": "validacion",
            "Indicador": "filas energia con n_raw_rows inesperado",
            "Valor": str(energy_unexpected_raw_rows),
        },
        {
            "Bloque": "validacion",
            "Indicador": "filas energia parciales toleradas por borde de ventana",
            "Valor": str(energy_boundary_partial_rows),
        },
        {
            "Bloque": "validacion",
            "Indicador": "filas energia con n_raw_rows inesperado bruto",
            "Valor": str(energy_unexpected_raw_rows_total),
        },
        {
            "Bloque": "validacion",
            "Indicador": "duplicados energia limpia",
            "Valor": str(
                duplicate_count(
                    energy_clean_rows,
                    key_fields=("Serie", "valid_time_utc"),
                )
            ),
        },
        {
            "Bloque": "validacion",
            "Indicador": "duplicados weather punto",
            "Valor": str(
                duplicate_count(
                    weather_point_rows,
                    key_fields=("Punto", "valid_time_utc"),
                )
            ),
        },
        {
            "Bloque": "validacion",
            "Indicador": "duplicados weather peninsular",
            "Valor": str(
                duplicate_count(
                    weather_peninsular_rows,
                    key_fields=("valid_time_utc",),
                )
            ),
        },
        {
            "Bloque": "validacion",
            "Indicador": "filas energia negativas",
            "Valor": str(energy_negative_values),
        },
        {
            "Bloque": "validacion",
            "Indicador": "filas energia con magnitud fuente inesperada",
            "Valor": str(energy_magnitude_mismatches),
        },
        {
            "Bloque": "validacion",
            "Indicador": "filas energia con resolucion fuente inesperada",
            "Valor": str(energy_resolution_mismatches),
        },
        {
            "Bloque": "validacion",
            "Indicador": "humidity fuera de rango",
            "Valor": str(humidity_out_of_range),
        },
        {
            "Bloque": "validacion",
            "Indicador": "radiacion negativa",
            "Valor": str(negative_radiation),
        },
        {
            "Bloque": "validacion",
            "Indicador": "cloud_cover fuera de rango",
            "Valor": str(invalid_cloud_cover),
        },
        {
            "Bloque": "validacion",
            "Indicador": "horizonte weather minimo_horas",
            "Valor": str(min(weather_horizons) if weather_horizons else 0),
        },
        {
            "Bloque": "validacion",
            "Indicador": "horizonte weather maximo_horas",
            "Valor": str(max(weather_horizons) if weather_horizons else 0),
        },
        {
            "Bloque": "validacion",
            "Indicador": "puntos minimos por hora peninsular",
            "Valor": str(min_points),
        },
        {
            "Bloque": "validacion",
            "Indicador": "puntos maximos por hora peninsular",
            "Valor": str(max_points),
        },
        {
            "Bloque": "validacion",
            "Indicador": "puntos esperados Open-Meteo",
            "Valor": str(expected_points),
        },
        {
            "Bloque": "validacion",
            "Indicador": "horas comunes energia",
            "Valor": str(len(energy_common_support)),
        },
        {
            "Bloque": "validacion",
            "Indicador": "horas comunes energia-weather",
            "Valor": str(len(shared_support)),
        },
    ]


def build_energy_semantics_audit_rows(
    energy_rows: Sequence[dict[str, Any]],
) -> list[dict[str, str]]:
    if not energy_rows:
        return [
            {
                "Serie": "sin_datos",
                "Familia": "sin_datos",
                "Magnitud fuente": "sin_datos",
                "Resolucion fuente (min)": "0",
                "Regla conversion horaria": "sin_datos",
                "Unidad comparable": "sin_datos",
                "Filas": "0",
            }
        ]

    rows: list[dict[str, str]] = []
    for serie in sorted({str(row["Serie"]) for row in energy_rows}):
        series_rows = [row for row in energy_rows if str(row["Serie"]) == serie]
        first = series_rows[0]
        rows.append(
            {
                "Serie": serie,
                "Familia": str(first["Familia"]),
                "Magnitud fuente": normalize_esios_magnitude_name(first.get("source_magnitude")),
                "Resolucion fuente (min)": str(first.get("source_resolution_minutes")),
                "Regla conversion horaria": str(first.get("hourly_conversion_rule")),
                "Unidad comparable": str(first.get("comparable_unit")),
                "Filas": str(len(series_rows)),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# SQLite checkpoints and artifact persistence
# ---------------------------------------------------------------------------


def open_sqlite_connection(settings: ProjectSettings | None = None) -> sqlite3.Connection:
    resolved = settings or load_settings()
    ensure_runtime_dirs(resolved)
    connection = sqlite3.connect(resolved.db_path)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS notebook_artifacts (
            notebook_key TEXT NOT NULL,
            artifact_name TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            created_at_utc TEXT NOT NULL,
            PRIMARY KEY (notebook_key, artifact_name)
        )
        """
    )
    connection.commit()


def checkpoint_exists(
    connection: sqlite3.Connection,
    notebook_key: str,
    artifact_name: str,
) -> bool:
    row = connection.execute(
        """
        SELECT 1
        FROM notebook_artifacts
        WHERE notebook_key = ? AND artifact_name = ?
        """,
        (notebook_key, artifact_name),
    ).fetchone()
    return row is not None


def save_notebook_artifact(
    connection: sqlite3.Connection,
    notebook_key: str,
    artifact_name: str,
    payload: Any,
) -> None:
    serialized = json.dumps(payload, ensure_ascii=False, indent=2)
    connection.execute(
        """
        INSERT INTO notebook_artifacts (
            notebook_key,
            artifact_name,
            payload_json,
            created_at_utc
        )
        VALUES (?, ?, ?, ?)
        ON CONFLICT(notebook_key, artifact_name) DO UPDATE SET
            payload_json = excluded.payload_json,
            created_at_utc = excluded.created_at_utc
        """,
        (
            notebook_key,
            artifact_name,
            serialized,
            datetime.now(timezone.utc).isoformat(),
        ),
    )
    connection.commit()


def load_notebook_artifact(
    connection: sqlite3.Connection,
    notebook_key: str,
    artifact_name: str,
) -> Any | None:
    row = connection.execute(
        """
        SELECT payload_json
        FROM notebook_artifacts
        WHERE notebook_key = ? AND artifact_name = ?
        """,
        (notebook_key, artifact_name),
    ).fetchone()
    if row is None:
        return None
    return json.loads(row["payload_json"])


# ---------------------------------------------------------------------------
# Raw API download helpers
# ---------------------------------------------------------------------------


_OMIE_FILENAME_RE = re.compile(r"marginalpdbc_(\d{8})\.(\d+)")


def fetch_esios_indicator_payload(
    indicator_id: int,
    *,
    start_date: str,
    end_date: str,
    settings: ProjectSettings | None = None,
    chunk_days: int | None = None,
) -> dict[str, Any]:
    resolved = settings or load_settings()
    if not resolved.esios_api_key:
        raise ValueError("ESIOS_API_KEY es obligatorio para descargar desde ESIOS.")

    headers = {
        "Accept": "application/json; application/vnd.esios-api-v2+json",
        "Content-Type": "application/json",
        "x-api-key": resolved.esios_api_key,
        "User-Agent": "daniela-tfg-notebooks/0.1.0",
    }
    url = f"https://api.esios.ree.es/indicators/{indicator_id}"

    if chunk_days is None:
        return request_json(
            url,
            params={"start_date": start_date, "end_date": end_date},
            headers=headers,
            timeout_s=120.0,
            retries=5,
        )

    start = parse_iso_date(start_date)
    end = parse_iso_date(end_date)
    payloads: list[dict[str, Any]] = []
    requested_windows: list[dict[str, str]] = []
    seen_values: set[str] = set()
    merged_values: list[dict[str, Any]] = []

    for chunk_start, chunk_end in date_windows(start, end, chunk_days=chunk_days, overlap_days=1):
        payload = request_json(
            url,
            params={
                "start_date": chunk_start.isoformat(),
                "end_date": chunk_end.isoformat(),
            },
            headers=headers,
            timeout_s=120.0,
            retries=5,
        )
        payloads.append(payload)
        requested_windows.append(
            {
                "start_date": chunk_start.isoformat(),
                "end_date": chunk_end.isoformat(),
            }
        )
        for value_row in payload.get("indicator", {}).get("values", []):
            fingerprint = json.dumps(value_row, sort_keys=True, ensure_ascii=False)
            if fingerprint in seen_values:
                continue
            seen_values.add(fingerprint)
            merged_values.append(value_row)

    if not payloads:
        return {"indicator": {"id": indicator_id, "values": []}, "requested_windows": []}

    merged_payload = dict(payloads[0])
    merged_indicator = dict(merged_payload.get("indicator", {}))
    merged_indicator["id"] = merged_indicator.get("id", indicator_id)
    merged_indicator["values"] = sorted(
        merged_values,
        key=lambda item: item.get("datetime_utc")
        or item.get("tz_time")
        or item.get("datetime")
        or "",
    )

    updated_markers = [
        str(payload.get("indicator", {}).get("values_updated_at", "")).strip()
        for payload in payloads
        if payload.get("indicator", {}).get("values_updated_at")
    ]
    if updated_markers:
        merged_indicator["values_updated_at"] = max(updated_markers)

    merged_payload["indicator"] = merged_indicator
    merged_payload["requested_windows"] = requested_windows
    merged_payload["chunk_days"] = chunk_days
    merged_payload["chunk_overlap_days"] = 1
    return merged_payload


def fetch_open_meteo_run_payload(
    *,
    latitude: float,
    longitude: float,
    run: str,
    forecast_days: int = 2,
) -> dict[str, Any]:
    normalized_run = run.replace("Z", "")
    if normalized_run.endswith(":00:00"):
        normalized_run = normalized_run[:-3]
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "forecast_days": forecast_days,
        "hourly": ",".join(OPEN_METEO_HOURLY_VARIABLES),
        "timezone": "UTC",
    }
    single_runs_url = "https://single-runs-api.open-meteo.com/v1/forecast"
    try:
        payload = request_json(
            single_runs_url,
            params={**params, "run": normalized_run},
            timeout_s=20.0,
            retries=1,
        )
        payload["requested_run"] = normalized_run
        payload["source_endpoint"] = "single-runs-api"
        payload["fallback_used"] = False
        payload["fallback_reason"] = None
        payload["issue_time_semantics"] = "exact_run_parameter"
        return payload
    except Exception as error:
        run_date = parse_iso_date(normalized_run.split("T", 1)[0])
        fallback_end = run_date + timedelta(days=max(forecast_days - 1, 0))
        payload = request_json(
            "https://historical-forecast-api.open-meteo.com/v1/forecast",
            params={
                "latitude": latitude,
                "longitude": longitude,
                "start_date": run_date.isoformat(),
                "end_date": fallback_end.isoformat(),
                "hourly": ",".join(OPEN_METEO_HOURLY_VARIABLES),
                "timezone": "UTC",
            },
            timeout_s=60.0,
            retries=2,
        )
        payload["requested_run"] = normalized_run
        payload["source_endpoint"] = "historical-forecast-api"
        payload["fallback_used"] = True
        payload["fallback_reason"] = f"{type(error).__name__}: {error}"
        payload["issue_time_semantics"] = "fallback_continuous_historical_forecast"
        return payload


def merge_open_meteo_historical_payloads(
    payloads: Sequence[dict[str, Any]],
    *,
    latitude: float,
    longitude: float,
    start_date: str,
    end_date: str,
    requested_windows: Sequence[dict[str, str]] | None = None,
) -> dict[str, Any]:
    if not payloads:
        return {
            "latitude": latitude,
            "longitude": longitude,
            "hourly_units": {"time": "iso8601"},
            "hourly": {"time": []},
            "requested_start_date": start_date,
            "requested_end_date": end_date,
            "requested_windows": list(requested_windows or []),
            "source_endpoint": "historical-forecast-api",
            "fallback_used": False,
            "fallback_reason": None,
            "issue_time_semantics": "continuous_historical_forecast",
        }

    merged_payload = dict(payloads[0])
    merged_hourly = {
        key: list(value)
        for key, value in payloads[0].get("hourly", {}).items()
    }
    seen_times = set(merged_hourly.get("time", []))

    for payload in payloads[1:]:
        hourly = payload.get("hourly", {})
        times = list(hourly.get("time", []))
        for idx, time_value in enumerate(times):
            if time_value in seen_times:
                continue
            seen_times.add(time_value)
            merged_hourly.setdefault("time", []).append(time_value)
            for field, values in hourly.items():
                if field == "time":
                    continue
                merged_hourly.setdefault(field, []).append(values[idx] if idx < len(values) else None)

    merged_payload["hourly"] = merged_hourly
    merged_payload["requested_start_date"] = start_date
    merged_payload["requested_end_date"] = end_date
    merged_payload["requested_windows"] = list(requested_windows or [])
    merged_payload["source_endpoint"] = "historical-forecast-api"
    merged_payload["fallback_used"] = False
    merged_payload["fallback_reason"] = None
    merged_payload["issue_time_semantics"] = "continuous_historical_forecast"
    return merged_payload


def fetch_open_meteo_historical_payload(
    *,
    latitude: float,
    longitude: float,
    start_date: str,
    end_date: str,
    chunk_days: int | None = None,
) -> dict[str, Any]:
    url = "https://historical-forecast-api.open-meteo.com/v1/forecast"
    base_params = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": ",".join(OPEN_METEO_HOURLY_VARIABLES),
        "timezone": "UTC",
    }

    if chunk_days is None:
        payload = request_json(
            url,
            params={
                **base_params,
                "start_date": start_date,
                "end_date": end_date,
            },
            timeout_s=90.0,
            retries=5,
        )
        return merge_open_meteo_historical_payloads(
            [payload],
            latitude=latitude,
            longitude=longitude,
            start_date=start_date,
            end_date=end_date,
        )

    start = parse_iso_date(start_date)
    end = parse_iso_date(end_date)
    payloads: list[dict[str, Any]] = []
    requested_windows: list[dict[str, str]] = []

    for chunk_start, chunk_end in date_windows(start, end, chunk_days=chunk_days):
        payload = request_json(
            url,
            params={
                **base_params,
                "start_date": chunk_start.isoformat(),
                "end_date": chunk_end.isoformat(),
            },
            timeout_s=90.0,
            retries=5,
        )
        payloads.append(payload)
        requested_windows.append(
            {
                "start_date": chunk_start.isoformat(),
                "end_date": chunk_end.isoformat(),
            }
        )

    return merge_open_meteo_historical_payloads(
        payloads,
        latitude=latitude,
        longitude=longitude,
        start_date=start_date,
        end_date=end_date,
        requested_windows=requested_windows,
    )


def resolve_omie_filename(trading_date: date, *, settings: ProjectSettings | None = None) -> str:
    resolved = settings or load_settings()
    default_filename = f"marginalpdbc_{trading_date.strftime('%Y%m%d')}.1"
    try:
        request_bytes(
            f"{resolved.omie_base_url.rstrip('/')}/file-download",
            params={"parents": "marginalpdbc", "filename": default_filename},
            timeout_s=45.0,
            retries=1,
        )
        return default_filename
    except HTTPError as error:
        if error.code not in {404, 410}:
            raise

    listing_url = f"{resolved.omie_base_url.rstrip('/')}/file-access-list"
    listing = request_bytes(
        listing_url,
        params={
            "dir": "Precios horarios del mercado diario en España",
            "parents": "/Mercado Diario/1. Precios",
            "realdir": "marginalpdbc",
        },
        timeout_s=45.0,
    ).decode("utf-8", errors="replace")
    expected_date = trading_date.strftime("%Y%m%d")
    matches = [
        match.group(0)
        for match in _OMIE_FILENAME_RE.finditer(listing)
        if match.group(1) == expected_date
    ]
    if not matches:
        raise FileNotFoundError(
            f"No se ha encontrado fichero OMIE para {trading_date.isoformat()}."
        )
    return max(matches, key=lambda filename: int(filename.rsplit(".", 1)[1]))


def fetch_omie_file(
    trading_date: date,
    *,
    settings: ProjectSettings | None = None,
) -> tuple[str, bytes]:
    resolved = settings or load_settings()
    filename = resolve_omie_filename(trading_date, settings=resolved)
    payload = request_bytes(
        f"{resolved.omie_base_url.rstrip('/')}/file-download",
        params={"parents": "marginalpdbc", "filename": filename},
        timeout_s=45.0,
    )
    return filename, payload


def load_json_file(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def strip_deprecated_open_meteo_hourly_fields(payload: dict[str, Any]) -> tuple[dict[str, Any], int]:
    cleaned = dict(payload)
    hourly = dict(cleaned.get("hourly", {}))
    hourly_units = dict(cleaned.get("hourly_units", {}))
    removed_count = 0

    for field in DEPRECATED_OPEN_METEO_HOURLY_VARIABLES:
        if field in hourly:
            del hourly[field]
            removed_count += 1
        if field in hourly_units:
            del hourly_units[field]
            removed_count += 1

    cleaned["hourly"] = hourly
    if "hourly_units" in cleaned:
        cleaned["hourly_units"] = hourly_units
    return cleaned, removed_count


def load_open_meteo_json_file(path: Path) -> dict[str, Any]:
    payload = load_json_file(path)
    cleaned, removed_count = strip_deprecated_open_meteo_hourly_fields(payload)
    if removed_count:
        path.write_text(
            json.dumps(cleaned, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return cleaned


def download_real_ingestion_inputs(
    *,
    start_date: str,
    end_date: str,
    weather_run_hour: str = "00:00",
    settings: ProjectSettings | None = None,
    output_dir: Path | None = None,
    force_refresh: bool = False,
) -> dict[str, Any]:
    resolved = settings or load_settings()
    ensure_runtime_dirs(resolved)

    start = parse_iso_date(start_date)
    end = parse_iso_date(end_date)
    if start > end:
        raise ValueError("start_date no puede ser posterior a end_date.")

    window_label = f"{start.isoformat()}_{end.isoformat()}"
    base_dir = output_dir or (
        project_root() / "data" / "checkpoints" / f"ingesta_real_{window_label}"
    )
    esios_dir = base_dir / "esios"
    weather_dir = base_dir / "open_meteo_single_runs"
    esios_dir.mkdir(parents=True, exist_ok=True)
    weather_dir.mkdir(parents=True, exist_ok=True)

    energy_raw_rows: list[dict[str, Any]] = []
    weather_raw_rows: list[dict[str, Any]] = []
    weather_missing_rows_dropped = 0

    energy_summary: list[dict[str, Any]] = []
    weather_summary: list[dict[str, Any]] = []

    for series in ESIOS_SERIES:
        indicator_id = int(series["Indicador"])
        logical_name = str(series["Serie"])
        file_path = esios_dir / f"{indicator_id}_{logical_name}.json"
        refresh_esios_cache = force_refresh
        if file_path.exists() and not refresh_esios_cache:
            payload = load_json_file(file_path)
            requested_windows = payload.get("requested_windows")
            if requested_windows and payload.get("chunk_overlap_days") != 1:
                refresh_esios_cache = True

        if file_path.exists() and not refresh_esios_cache:
            payload = load_json_file(file_path)
            source_mode = "cache"
        else:
            payload = fetch_esios_indicator_payload(
                indicator_id,
                start_date=start.isoformat(),
                end_date=end.isoformat(),
                settings=resolved,
                chunk_days=31,
            )
            file_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            source_mode = "network"

        extracted_rows = extract_esios_raw_rows(
            payload,
            logical_name=logical_name,
            timezone_name=resolved.peninsular_timezone,
        )
        energy_raw_rows.extend(extracted_rows)
        energy_summary.append(
            {
                "Indicador": indicator_id,
                "Serie": logical_name,
                "Filas raw": len(extracted_rows),
                "Origen": source_mode,
                "Path": str(file_path),
            }
        )

    for point in resolved.open_meteo_points:
        latitude, longitude = parse_point_label(point)
        point_dir = weather_dir / point.replace(",", "_")
        point_dir.mkdir(parents=True, exist_ok=True)
        file_path = point_dir / f"{start.isoformat()}_{end.isoformat()}.json"
        if file_path.exists() and not force_refresh:
            payload = load_open_meteo_json_file(file_path)
            source_mode = "cache"
        else:
            chunk_payloads: list[dict[str, Any]] = []
            chunk_sources: set[str] = set()
            for chunk_start, chunk_end in date_windows(start, end, chunk_days=31):
                chunk_file = point_dir / f"{chunk_start.isoformat()}_{chunk_end.isoformat()}.json"
                if chunk_file.exists() and not force_refresh:
                    chunk_payload = load_open_meteo_json_file(chunk_file)
                    chunk_sources.add("cache")
                else:
                    chunk_payload = fetch_open_meteo_historical_payload(
                        latitude=latitude,
                        longitude=longitude,
                        start_date=chunk_start.isoformat(),
                        end_date=chunk_end.isoformat(),
                    )
                    chunk_file.write_text(
                        json.dumps(chunk_payload, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
                    chunk_sources.add("network")
                chunk_payloads.append(chunk_payload)

            payload = merge_open_meteo_historical_payloads(
                chunk_payloads,
                latitude=latitude,
                longitude=longitude,
                start_date=start.isoformat(),
                end_date=end.isoformat(),
                requested_windows=[
                    {
                        "start_date": chunk_start.isoformat(),
                        "end_date": chunk_end.isoformat(),
                    }
                    for chunk_start, chunk_end in date_windows(start, end, chunk_days=31)
                ],
            )
            file_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            source_mode = "cache" if chunk_sources == {"cache"} else "mixed" if "cache" in chunk_sources else "network"

        extracted_rows, dropped_missing = extract_open_meteo_historical_rows(
            payload,
            point_label=point,
            weather_run_hour=weather_run_hour,
        )
        weather_raw_rows.extend(extracted_rows)
        weather_missing_rows_dropped += dropped_missing
        weather_summary.append(
            {
                "Punto": point,
                "Run": f"diario_{weather_run_hour}_UTC",
                "Filas raw": len(extracted_rows),
                "Filas omitidas por missing": dropped_missing,
                "Endpoint": payload.get("source_endpoint", "historical-forecast-api"),
                "Origen": source_mode,
                "Path": str(file_path),
            }
        )

    raw_inventory = [
        {
            "Bloque": "energia",
            "Series": f"{len(ESIOS_SERIES)} series ESIOS reales ({start.isoformat()} a {end.isoformat()})",
            "Resolucion original": "5 y 15 min",
            "Destino limpio": "horario",
        },
        {
            "Bloque": "weather",
            "Series": (
                f"Open-Meteo historical forecast real en {len(resolved.open_meteo_points)} puntos "
                f"con run_time operativo diario {weather_run_hour} UTC"
            ),
            "Resolucion original": "1 h",
            "Destino limpio": "1 h por punto + agregado peninsular",
        },
    ]

    summary = {
        "window_start": start.isoformat(),
        "window_end": end.isoformat(),
        "weather_run_hour": weather_run_hour,
        "output_dir": str(base_dir),
        "raw_inventory": raw_inventory,
        "energy": {
            "rows_raw": len(energy_raw_rows),
            "series": energy_summary,
        },
        "weather": {
            "rows_raw": len(weather_raw_rows),
            "rows_missing_dropped": weather_missing_rows_dropped,
            "runs": weather_summary,
        },
    }
    return {
        "energy_raw_rows": energy_raw_rows,
        "weather_raw_rows": weather_raw_rows,
        "raw_inventory": raw_inventory,
        "download_summary": summary,
    }


def download_recent_api_smoke(
    *,
    months: int = 3,
    end_date: str | None = None,
    weather_run_hour: str = "00:00",
    weather_download_mode: str = "historical-bulk",
    weather_chunk_days: int = 7,
    settings: ProjectSettings | None = None,
    output_dir: Path | None = None,
    notebook_key: str = "api_smoke",
    artifact_name: str = "recent_api_download_smoke",
) -> dict[str, Any]:
    resolved = settings or load_settings()
    ensure_runtime_dirs(resolved)

    anchor_end = parse_iso_date(end_date or resolved.training_end)
    anchor_start = subtract_calendar_months(anchor_end, months)
    window_label = f"{anchor_start.isoformat()}_{anchor_end.isoformat()}"
    smoke_dir = output_dir or (
        project_root() / "data" / "checkpoints" / f"api_smoke_{window_label}"
    )
    esios_dir = smoke_dir / "esios"
    weather_dir = smoke_dir / "open_meteo"
    omie_dir = smoke_dir / "omie"
    esios_dir.mkdir(parents=True, exist_ok=True)
    weather_dir.mkdir(parents=True, exist_ok=True)
    omie_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "window_start": anchor_start.isoformat(),
        "window_end": anchor_end.isoformat(),
        "output_dir": str(smoke_dir),
        "weather_run_hour": weather_run_hour,
        "weather_download_mode": weather_download_mode,
        "weather_chunk_days": weather_chunk_days,
        "esios": {
            "series_requested": len(ESIOS_SERIES),
            "series_downloaded": 0,
            "rows_downloaded": 0,
            "files": [],
        },
        "open_meteo": {
            "download_mode": weather_download_mode,
            "points_requested": list(resolved.open_meteo_points),
            "requests_requested": 0,
            "requests_downloaded": 0,
            "runs_requested": 0,
            "runs_downloaded": 0,
            "rows_downloaded": 0,
            "failures": [],
            "files": [],
        },
        "omie": {
            "days_requested": 0,
            "days_downloaded": 0,
            "rows_downloaded": 0,
            "failures": [],
            "files": [],
        },
    }

    for series in ESIOS_SERIES:
        indicator_id = int(series["Indicador"])
        logical_name = str(series["Serie"])
        payload = fetch_esios_indicator_payload(
            indicator_id,
            start_date=anchor_start.isoformat(),
            end_date=anchor_end.isoformat(),
            settings=resolved,
        )
        file_path = esios_dir / f"{indicator_id}_{logical_name}.json"
        file_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        row_count = len(payload.get("indicator", {}).get("values", []))
        summary["esios"]["series_downloaded"] += 1
        summary["esios"]["rows_downloaded"] += row_count
        summary["esios"]["files"].append(
            {
                "indicator_id": indicator_id,
                "logical_name": logical_name,
                "rows": row_count,
                "path": str(file_path),
                "values_updated_at": payload.get("indicator", {}).get("values_updated_at"),
            }
        )

    if weather_download_mode == "historical-bulk":
        for point in resolved.open_meteo_points:
            latitude, longitude = parse_point_label(point)
            point_dir = weather_dir / point.replace(",", "_")
            point_dir.mkdir(parents=True, exist_ok=True)
            for chunk_start, chunk_end in date_windows(
                anchor_start,
                anchor_end,
                chunk_days=weather_chunk_days,
            ):
                file_path = point_dir / f"{chunk_start.isoformat()}_{chunk_end.isoformat()}.json"
                summary["open_meteo"]["requests_requested"] += 1
                try:
                    payload = fetch_open_meteo_historical_payload(
                        latitude=latitude,
                        longitude=longitude,
                        start_date=chunk_start.isoformat(),
                        end_date=chunk_end.isoformat(),
                    )
                    file_path.write_text(
                        json.dumps(payload, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
                    row_count = len(payload.get("hourly", {}).get("time", []))
                    summary["open_meteo"]["requests_downloaded"] += 1
                    summary["open_meteo"]["rows_downloaded"] += row_count
                    summary["open_meteo"]["files"].append(
                        {
                            "point": point,
                            "start_date": chunk_start.isoformat(),
                            "end_date": chunk_end.isoformat(),
                            "rows": row_count,
                            "source_endpoint": payload.get("source_endpoint"),
                            "path": str(file_path),
                        }
                    )
                except Exception as error:
                    summary["open_meteo"]["failures"].append(
                        {
                            "point": point,
                            "start_date": chunk_start.isoformat(),
                            "end_date": chunk_end.isoformat(),
                            "error_type": type(error).__name__,
                            "error": str(error),
                        }
                    )
    elif weather_download_mode == "single-runs-daily":
        for run_date in iter_date_range(anchor_start, anchor_end):
            run_iso = f"{run_date.isoformat()}T{weather_run_hour}"
            for point in resolved.open_meteo_points:
                latitude, longitude = parse_point_label(point)
                summary["open_meteo"]["runs_requested"] += 1
                point_dir = weather_dir / point.replace(",", "_")
                point_dir.mkdir(parents=True, exist_ok=True)
                file_path = point_dir / f"{run_date.isoformat()}.json"
                try:
                    payload = fetch_open_meteo_run_payload(
                        latitude=latitude,
                        longitude=longitude,
                        run=run_iso,
                        forecast_days=2,
                    )
                    file_path.write_text(
                        json.dumps(payload, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
                    row_count = len(payload.get("hourly", {}).get("time", []))
                    summary["open_meteo"]["runs_downloaded"] += 1
                    summary["open_meteo"]["rows_downloaded"] += row_count
                    summary["open_meteo"]["files"].append(
                        {
                            "point": point,
                            "run": run_iso,
                            "rows": row_count,
                            "source_endpoint": payload.get("source_endpoint"),
                            "path": str(file_path),
                        }
                    )
                except Exception as error:
                    summary["open_meteo"]["failures"].append(
                        {
                            "point": point,
                            "run": run_iso,
                            "error_type": type(error).__name__,
                            "error": str(error),
                        }
                    )
    else:
        raise ValueError(
            "weather_download_mode debe ser 'historical-bulk' o 'single-runs-daily'."
        )

    for trading_date in iter_date_range(anchor_start, anchor_end):
        summary["omie"]["days_requested"] += 1
        try:
            filename, payload = fetch_omie_file(trading_date, settings=resolved)
            file_path = omie_dir / filename
            file_path.write_bytes(payload)
            lines = payload.decode("utf-8-sig", errors="replace").splitlines()
            row_count = sum(
                1
                for line in lines
                if line.strip() and line[0].isdigit()
            )
            summary["omie"]["days_downloaded"] += 1
            summary["omie"]["rows_downloaded"] += row_count
            summary["omie"]["files"].append(
                {
                    "trading_date": trading_date.isoformat(),
                    "filename": filename,
                    "rows": row_count,
                    "path": str(file_path),
                }
            )
        except Exception as error:
            summary["omie"]["failures"].append(
                {
                    "trading_date": trading_date.isoformat(),
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
            )

    summary_path = smoke_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    summary["summary_path"] = str(summary_path)

    connection = open_sqlite_connection(resolved)
    try:
        initialize_database(connection)
        save_notebook_artifact(
            connection,
            notebook_key,
            artifact_name,
            summary,
        )
    finally:
        connection.close()

    return summary


# ---------------------------------------------------------------------------
# Notebook presentation helpers
# ---------------------------------------------------------------------------


def records_to_html_table(records: Sequence[dict[str, Any]]) -> str:
    if not records:
        return "<p><em>Sin filas para mostrar.</em></p>"

    headers = list(records[0].keys())
    head_html = "".join(f"<th>{html.escape(str(header))}</th>" for header in headers)
    body_rows: list[str] = []
    for record in records:
        values = "".join(
            f"<td>{html.escape(str(record.get(header, '')))}</td>"
            for header in headers
        )
        body_rows.append(f"<tr>{values}</tr>")

    return (
        "<table>"
        f"<thead><tr>{head_html}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table>"
    )


def display_table(records: Sequence[dict[str, Any]], title: str | None = None) -> None:
    try:
        from IPython.display import HTML, Markdown, display
    except ImportError:  # pragma: no cover - fallback for plain Python usage
        if title:
            print(title)
        print(records_to_html_table(records))
        return

    if title:
        display(Markdown(f"### {title}"))
    display(HTML(records_to_html_table(records)))


def build_footer_markdown(
    *,
    read_items: Iterable[str],
    generated_items: Iterable[str],
    persisted_items: Iterable[str],
    next_notebook: str,
) -> str:
    read_block = "\n".join(f"- {item}" for item in read_items)
    generated_block = "\n".join(f"- {item}" for item in generated_items)
    persisted_block = "\n".join(f"- {item}" for item in persisted_items)
    return (
        "## Cierre del notebook\n\n"
        "### Que ha leido\n"
        f"{read_block}\n\n"
        "### Que ha generado\n"
        f"{generated_block}\n\n"
        "### Que ha persistido\n"
        f"{persisted_block}\n\n"
        "### Siguiente notebook esperado\n"
        f"- `{next_notebook}`\n"
    )


def project_summary_payload(settings: ProjectSettings) -> dict[str, Any]:
    return {
        "settings": asdict(settings) | {"db_path": str(settings.db_path)},
        "sources": build_source_overview_rows(settings),
        "esios_series": list(ESIOS_SERIES),
        "open_meteo": build_open_meteo_rows(settings),
        "spatial_weights": cosine_latitude_weights(settings.open_meteo_points),
        "temporal_contracts": build_temporal_contract_rows(),
        "weather_features": build_weather_feature_rows(),
        "strategies": build_strategy_rows(),
        "modeling_families": build_modeling_family_rows(),
        "derived_analytics": build_derived_analytics_rows(),
        "scope_limits": build_scope_limit_rows(),
    }


# ---------------------------------------------------------------------------
# Extension points reserved for later notebooks
# ---------------------------------------------------------------------------


def load_clean_checkpoint(
    connection: sqlite3.Connection,
    *,
    artifact_name: str = "salida_limpia_final_estandarizacion",
) -> Any | None:
    return load_notebook_artifact(
        connection,
        "02_limpieza_y_estandarizacion",
        artifact_name,
    )


def load_descriptive_checkpoint(
    connection: sqlite3.Connection,
    *,
    artifact_name: str = "descripcion_general_dataset",
) -> Any | None:
    return load_notebook_artifact(
        connection,
        "03_descripcion_datos",
        artifact_name,
    )


def load_temporal_analysis_checkpoint(
    connection: sqlite3.Connection,
    *,
    artifact_name: str = "analisis_temporal_series",
) -> Any | None:
    return load_notebook_artifact(
        connection,
        "04_analisis_temporal",
        artifact_name,
    )


def load_modeling_dataset(
    connection: sqlite3.Connection,
    *,
    artifact_name: str = "dataset_final_modelado",
) -> Any | None:
    if not isinstance(connection, sqlite3.Connection):
        raise TypeError("load_modeling_dataset requiere una conexion sqlite3.Connection.")
    return load_notebook_artifact(
        connection,
        "05_dataset_modelado",
        artifact_name,
    )


def load_baselines_bundle(
    connection: sqlite3.Connection,
    *,
    artifact_name: str = "baselines_reference_bundle",
) -> Any | None:
    if not isinstance(connection, sqlite3.Connection):
        raise TypeError("load_baselines_bundle requiere una conexion sqlite3.Connection.")
    return load_notebook_artifact(
        connection,
        "06_baselines",
        artifact_name,
    )


def load_statistical_models_bundle(
    connection: sqlite3.Connection,
    *,
    artifact_name: str = "modelos_estadisticos_bundle",
) -> Any | None:
    if not isinstance(connection, sqlite3.Connection):
        raise TypeError(
            "load_statistical_models_bundle requiere una conexion sqlite3.Connection."
        )
    return load_notebook_artifact(
        connection,
        "07_modelos_estadisticos",
        artifact_name,
    )


def load_prophet_models_bundle(
    connection: sqlite3.Connection,
    *,
    artifact_name: str = "modelos_prophet_bundle",
) -> Any | None:
    if not isinstance(connection, sqlite3.Connection):
        raise TypeError(
            "load_prophet_models_bundle requiere una conexion sqlite3.Connection."
        )
    return load_notebook_artifact(
        connection,
        "08_prophet",
        artifact_name,
    )


def load_boosting_models_bundle(
    connection: sqlite3.Connection,
    *,
    artifact_name: str = "modelos_boosting_bundle",
) -> Any | None:
    if not isinstance(connection, sqlite3.Connection):
        raise TypeError(
            "load_boosting_models_bundle requiere una conexion sqlite3.Connection."
        )
    return load_notebook_artifact(
        connection,
        "09_modelos_boosting",
        artifact_name,
    )


def load_sequential_models_bundle(
    connection: sqlite3.Connection,
    *,
    artifact_name: str = "modelos_secuenciales_bundle",
) -> Any | None:
    if not isinstance(connection, sqlite3.Connection):
        raise TypeError(
            "load_sequential_models_bundle requiere una conexion sqlite3.Connection."
        )
    return load_notebook_artifact(
        connection,
        "10_modelos_secuenciales",
        artifact_name,
    )


def load_hybrid_models_bundle(
    connection: sqlite3.Connection,
    *,
    artifact_name: str = "modelos_hibridos_bundle",
) -> Any | None:
    if not isinstance(connection, sqlite3.Connection):
        raise TypeError(
            "load_hybrid_models_bundle requiere una conexion sqlite3.Connection."
        )
    return load_notebook_artifact(
        connection,
        "11_modelo_hibrido",
        artifact_name,
    )


def load_model_comparison_bundle(
    connection: sqlite3.Connection,
    *,
    artifact_name: str = "comparacion_modelos_bundle",
) -> Any | None:
    if not isinstance(connection, sqlite3.Connection):
        raise TypeError(
            "load_model_comparison_bundle requiere una conexion sqlite3.Connection."
        )
    return load_notebook_artifact(
        connection,
        "12_comparacion_modelos",
        artifact_name,
    )


def load_net_load_duck_curve_bundle(
    connection: sqlite3.Connection,
    *,
    artifact_name: str = "net_load_duck_curve_bundle",
) -> Any | None:
    if not isinstance(connection, sqlite3.Connection):
        raise TypeError(
            "load_net_load_duck_curve_bundle requiere una conexion sqlite3.Connection."
        )
    return load_notebook_artifact(
        connection,
        "13_net_load_y_duck_curve",
        artifact_name,
    )


def simulate_duck_curve_bess(
    system_frame: pd.DataFrame,
    *,
    power_mw: float,
    energy_mwh: float,
    roundtrip_efficiency: float,
    charge_hours: tuple[int, ...] = (12, 13, 14, 15),
    discharge_hours: tuple[int, ...] = (19, 20, 21, 22),
    reset_daily: bool = True,
) -> pd.DataFrame:
    if not isinstance(system_frame, pd.DataFrame):
        raise TypeError("simulate_duck_curve_bess requiere un pandas.DataFrame.")

    required_columns = {"date_peninsular", "hour_local", "net_load_mw"}
    missing_columns = required_columns.difference(system_frame.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Faltan columnas obligatorias para el BESS: {missing}.")

    if power_mw <= 0 or energy_mwh <= 0:
        raise ValueError("power_mw y energy_mwh deben ser positivos.")
    if not 0 < roundtrip_efficiency <= 1:
        raise ValueError("roundtrip_efficiency debe estar en el intervalo (0, 1].")

    charge_efficiency = math.sqrt(roundtrip_efficiency)
    discharge_efficiency = math.sqrt(roundtrip_efficiency)
    simulated = (
        system_frame.copy()
        .sort_values(["date_peninsular", "hour_local"])
        .reset_index(drop=True)
    )
    simulated["bess_charge_mw"] = 0.0
    simulated["bess_discharge_mw"] = 0.0
    simulated["bess_soc_mwh"] = 0.0

    soc_mwh = 0.0
    current_date: str | None = None
    for index, row in simulated.iterrows():
        date_peninsular = row["date_peninsular"]
        if reset_daily and date_peninsular != current_date:
            soc_mwh = 0.0
        current_date = date_peninsular

        hour_local = int(row["hour_local"])
        charge_mw = 0.0
        discharge_mw = 0.0
        if hour_local in charge_hours:
            free_capacity_mwh = max(0.0, energy_mwh - soc_mwh)
            max_charge_mw = free_capacity_mwh / charge_efficiency if charge_efficiency else 0.0
            charge_mw = min(power_mw, max_charge_mw)
            soc_mwh = min(energy_mwh, soc_mwh + (charge_mw * charge_efficiency))
        elif hour_local in discharge_hours:
            max_discharge_mw = soc_mwh * discharge_efficiency
            discharge_mw = min(power_mw, max_discharge_mw)
            soc_mwh = max(0.0, soc_mwh - (discharge_mw / discharge_efficiency))

        simulated.at[index, "bess_charge_mw"] = round(float(charge_mw), 2)
        simulated.at[index, "bess_discharge_mw"] = round(float(discharge_mw), 2)
        simulated.at[index, "bess_soc_mwh"] = round(float(soc_mwh), 2)

    simulated["net_load_bess_mw"] = (
        simulated["net_load_mw"] + simulated["bess_charge_mw"] - simulated["bess_discharge_mw"]
    ).round(2)
    return simulated


def load_residual_price_bundle(
    connection: sqlite3.Connection,
    *,
    artifact_name: str = "demanda_residual_precio_bundle",
) -> Any | None:
    if not isinstance(connection, sqlite3.Connection):
        raise TypeError(
            "load_residual_price_bundle requiere una conexion sqlite3.Connection."
        )
    return load_notebook_artifact(
        connection,
        "14_demanda_residual_y_precio",
        artifact_name,
    )


def load_conclusions_summary(
    connection: sqlite3.Connection,
    *,
    artifact_name: str = "conclusiones_resumen",
) -> Any | None:
    if not isinstance(connection, sqlite3.Connection):
        raise TypeError(
            "load_conclusions_summary requiere una conexion sqlite3.Connection."
        )
    return load_notebook_artifact(
        connection,
        "15_conclusiones",
        artifact_name,
    )


def residual_acf_value(error_series: pd.Series, lag: int) -> float | None:
    if len(error_series) <= lag:
        return None
    value = error_series.astype(float).autocorr(lag=lag)
    return None if pd.isna(value) else float(value)


def normalize_autoregressive_residual_candidate_lags(
    candidate_lags: Iterable[int | Sequence[int]],
) -> tuple[tuple[int, ...], ...]:
    normalized: list[tuple[int, ...]] = []
    for candidate in candidate_lags:
        if isinstance(candidate, int):
            lag_set = (candidate,)
        else:
            lag_set = tuple(int(lag) for lag in candidate)
        lag_set = tuple(dict.fromkeys(lag for lag in lag_set if lag > 0))
        if lag_set and lag_set not in normalized:
            normalized.append(lag_set)
    return tuple(normalized)


def residual_lag_label(lags: Sequence[int]) -> str:
    return ",".join(str(lag) for lag in lags)


def residual_lag_summary(lags: Sequence[int]) -> str:
    lag_tuple = tuple(int(lag) for lag in lags)
    if len(lag_tuple) <= 8:
        return residual_lag_label(lag_tuple)
    if lag_tuple == tuple(range(lag_tuple[0], lag_tuple[-1] + 1)):
        return f"{lag_tuple[0]}..{lag_tuple[-1]}"
    return f"{len(lag_tuple)} retardos ({lag_tuple[0]}..{lag_tuple[-1]})"


def build_autoregressive_residual_correction_rows(
    prediction_frame: pd.DataFrame,
    *,
    candidate_lags: Iterable[int | Sequence[int]] = (
        1,
        2,
        3,
        6,
        12,
        24,
        36,
        48,
        (1, 3),
        (1, 6),
        (1, 12),
        (1, 24),
        (3, 6),
        (12, 24),
        (24, 48),
        (1, 3, 6),
        (1, 6, 24),
        (1, 12, 24),
        (1, 24, 48),
        (3, 6, 24),
        (6, 24, 48),
    ),
    evaluation_lags: Iterable[int] = (1, 2, 3, 6, 12, 24, 36, 48),
    max_candidate_lag_count: int = 3,
    max_mae_reduction_fraction: float = 0.80,
    max_mae_increase_fraction: float = 0.05,
    validation_fraction: float = 0.30,
    min_residual_training_rows: int = 48,
    min_residual_validation_rows: int = 48,
    complexity_penalty: float = 0.015,
    mae_change_penalty: float = 0.05,
    ridge_alpha: float = 1.0,
) -> list[dict[str, Any]]:
    """Estimate residual AR filters for notebook diagnostics.

    The coefficients are fitted on the provided residual sequence, so the rows
    are diagnostic unless the caller supplies a proper training-only frame.
    """

    import numpy as np
    from statsmodels.stats.diagnostic import acorr_ljungbox

    if prediction_frame.empty:
        return []

    required_columns = {"Target", "Strategy", "ModelFamily"}
    if "ActualMW" in prediction_frame.columns and "PredictionMW" in prediction_frame.columns:
        actual_column = "ActualMW"
        prediction_column = "PredictionMW"
    elif "ObservedMW" in prediction_frame.columns and "PredictedMW" in prediction_frame.columns:
        actual_column = "ObservedMW"
        prediction_column = "PredictedMW"
    else:
        raise KeyError("prediction_frame requiere ActualMW/PredictionMW u ObservedMW/PredictedMW.")

    missing_columns = sorted(required_columns.difference(prediction_frame.columns))
    if missing_columns:
        raise KeyError(f"prediction_frame no contiene columnas requeridas: {missing_columns}.")

    candidate_lag_sets = tuple(
        lag_set
        for lag_set in normalize_autoregressive_residual_candidate_lags(candidate_lags)
        if len(lag_set) <= max_candidate_lag_count
    )
    evaluation_lag_set = tuple(dict.fromkeys(int(lag) for lag in evaluation_lags if int(lag) > 0))
    sort_columns = [
        column
        for column in ["ForecastOriginUTC", "TargetTimeUTC"]
        if column in prediction_frame.columns
    ]
    group_columns = ["Target", "Strategy", "ModelFamily"]
    rows: list[dict[str, Any]] = []

    for (target, strategy, model_family), group in prediction_frame.groupby(group_columns, sort=False):
        block = group.copy()
        if sort_columns:
            block = block.sort_values(sort_columns)
        block[actual_column] = pd.to_numeric(block[actual_column], errors="coerce")
        block[prediction_column] = pd.to_numeric(block[prediction_column], errors="coerce")
        block = block.replace([np.inf, -np.inf], np.nan).dropna(
            subset=[actual_column, prediction_column]
        )
        block = block[
            (block[actual_column].abs() <= 1_000_000_000.0)
            & (block[prediction_column].abs() <= 1_000_000_000.0)
        ]
        if block.empty:
            continue

        error = (
            block[prediction_column].astype(float).reset_index(drop=True)
            - block[actual_column].astype(float).reset_index(drop=True)
        )
        group_start = len(rows)

        for lag_set in candidate_lag_sets:
            if len(error) <= max(lag_set) + 1:
                continue
            lagged_frame = pd.DataFrame(
                {f"lagged_error_{lag}": error.shift(lag) for lag in lag_set}
            )
            candidate_frame = pd.concat(
                [pd.DataFrame({"error": error}), lagged_frame],
                axis=1,
            ).dropna().reset_index(drop=True)
            if candidate_frame.empty:
                continue

            validation_rows = max(
                int(min_residual_validation_rows),
                int(math.ceil(len(candidate_frame) * validation_fraction)),
            )
            train_rows = len(candidate_frame) - validation_rows
            if train_rows < min_residual_training_rows:
                train_rows = len(candidate_frame)
                validation_rows = 0
            train_frame = candidate_frame.iloc[:train_rows].reset_index(drop=True)
            validation_frame = (
                candidate_frame.iloc[train_rows:].reset_index(drop=True)
                if validation_rows
                else candidate_frame
            )
            if train_frame.empty or validation_frame.empty:
                continue

            lagged_columns = [f"lagged_error_{lag}" for lag in lag_set]
            train_design_matrix = train_frame[lagged_columns].to_numpy(dtype=float)
            train_response = train_frame["error"].to_numpy(dtype=float)
            validation_design_matrix = validation_frame[lagged_columns].to_numpy(dtype=float)
            validation_response = validation_frame["error"].to_numpy(dtype=float)
            original_error = pd.Series(validation_response)
            original_mae = float(original_error.abs().mean())
            base_acf_by_eval_lag = {
                lag: residual_acf_value(original_error, lag)
                for lag in evaluation_lag_set
            }
            base_acf_lag1 = base_acf_by_eval_lag.get(1)
            base_acf_lag24 = base_acf_by_eval_lag.get(24)
            base_acf_values = [
                abs(value)
                for value in base_acf_by_eval_lag.values()
                if value is not None
            ]
            base_max_abs_acf = max(base_acf_values) if base_acf_values else None
            base_mean_abs_acf = (
                float(sum(base_acf_values) / len(base_acf_values))
                if base_acf_values
                else None
            )
            penalty = float(ridge_alpha) * np.eye(train_design_matrix.shape[1])
            try:
                coefficient_values = np.linalg.solve(
                    train_design_matrix.T @ train_design_matrix + penalty,
                    train_design_matrix.T @ train_response,
                )
            except np.linalg.LinAlgError:
                coefficient_values = np.linalg.lstsq(
                    train_design_matrix,
                    train_response,
                    rcond=None,
                )[0]
            adjustment = validation_design_matrix @ coefficient_values
            corrected_error = pd.Series(validation_response - adjustment)
            corrected_acf_by_eval_lag = {
                lag: residual_acf_value(corrected_error, lag)
                for lag in evaluation_lag_set
            }
            corrected_acf_lag1 = corrected_acf_by_eval_lag.get(1)
            corrected_acf_lag24 = corrected_acf_by_eval_lag.get(24)
            corrected_acf_values = [
                abs(value)
                for value in corrected_acf_by_eval_lag.values()
                if value is not None
            ]
            corrected_max_abs_acf = max(corrected_acf_values) if corrected_acf_values else None
            corrected_mean_abs_acf = (
                float(sum(corrected_acf_values) / len(corrected_acf_values))
                if corrected_acf_values
                else None
            )
            lb_lag = min(24, max(1, len(corrected_error) // 10))
            lb_pvalue = None
            if len(corrected_error) > lb_lag:
                lb_pvalue = float(
                    acorr_ljungbox(corrected_error, lags=[lb_lag], return_df=True)[
                        "lb_pvalue"
                    ].iloc[0]
                )
            coefficient_by_lag = {
                str(lag): round(float(coefficient), 6)
                for lag, coefficient in zip(lag_set, coefficient_values, strict=True)
            }
            single_lag = len(lag_set) == 1
            lag_label = residual_lag_label(lag_set)
            lag_summary = residual_lag_summary(lag_set)
            corrected_mae = float(corrected_error.abs().mean())
            corrected_mae_ratio = corrected_mae / original_mae if original_mae else math.inf
            mae_lower_bound = 1.0 - max_mae_reduction_fraction
            mae_upper_bound = 1.0 + max_mae_increase_fraction
            if corrected_mae_ratio < mae_lower_bound:
                mae_guardrail_status = "MAE_REDUCTION_TOO_LARGE"
            elif corrected_mae_ratio > mae_upper_bound:
                mae_guardrail_status = "MAE_INCREASE_TOO_LARGE"
            else:
                mae_guardrail_status = "OK"
            residual_correction_score = None
            if corrected_max_abs_acf is not None:
                residual_correction_score = (
                    corrected_max_abs_acf
                    + (complexity_penalty * len(lag_set))
                    + (mae_change_penalty * abs(1.0 - corrected_mae_ratio))
                )
            rows.append(
                {
                    "Target": target,
                    "Strategy": strategy,
                    "ModelFamily": model_family,
                    "Intervention": f"corrector_residual_u_lag{lag_summary.replace(',', '_lag')}",
                    "CandidateLagHours": int(lag_set[0]) if single_lag else None,
                    "CandidateResidualLags": lag_label,
                    "CandidateResidualLagSummary": lag_summary,
                    "Coefficient": round(float(coefficient_values[0]), 6)
                    if single_lag
                    else None,
                    "CoefficientByLag": coefficient_by_lag,
                    "CandidateLagCount": len(lag_set),
                    "ComparableRows": int(len(candidate_frame)),
                    "ResidualCorrectionTrainingRows": int(len(train_frame)),
                    "ResidualCorrectionValidationRows": int(len(validation_frame)),
                    "EvaluationResidualLags": residual_lag_label(evaluation_lag_set),
                    "OriginalACF_lag1": round(base_acf_lag1, 4)
                    if base_acf_lag1 is not None
                    else None,
                    "OriginalACF_lag24": round(base_acf_lag24, 4)
                    if base_acf_lag24 is not None
                    else None,
                    "OriginalACFByEvalLag": {
                        str(lag): round(float(value), 4)
                        for lag, value in base_acf_by_eval_lag.items()
                        if value is not None
                    },
                    "CorrectedACFByEvalLag": {
                        str(lag): round(float(value), 4)
                        for lag, value in corrected_acf_by_eval_lag.items()
                        if value is not None
                    },
                    "OriginalMaxAbsACF_lag1_lag24": round(base_max_abs_acf, 4)
                    if base_max_abs_acf is not None
                    else None,
                    "CorrectedMaxAbsACF_lag1_lag24": round(corrected_max_abs_acf, 4)
                    if corrected_max_abs_acf is not None
                    else None,
                    "OriginalMaxAbsACF_EvalLags": round(base_max_abs_acf, 4)
                    if base_max_abs_acf is not None
                    else None,
                    "CorrectedMaxAbsACF_EvalLags": round(corrected_max_abs_acf, 4)
                    if corrected_max_abs_acf is not None
                    else None,
                    "OriginalMeanAbsACF_EvalLags": round(base_mean_abs_acf, 4)
                    if base_mean_abs_acf is not None
                    else None,
                    "CorrectedMeanAbsACF_EvalLags": round(corrected_mean_abs_acf, 4)
                    if corrected_mean_abs_acf is not None
                    else None,
                    "ResidualACFReduction": round(base_max_abs_acf - corrected_max_abs_acf, 4)
                    if base_max_abs_acf is not None and corrected_max_abs_acf is not None
                    else None,
                    "ResidualACFReductionEvalLags": round(base_max_abs_acf - corrected_max_abs_acf, 4)
                    if base_max_abs_acf is not None and corrected_max_abs_acf is not None
                    else None,
                    "ResidualCorrectionScore": round(residual_correction_score, 6)
                    if residual_correction_score is not None
                    else None,
                    "CorrectedACF_lag1": round(corrected_acf_lag1, 4)
                    if corrected_acf_lag1 is not None
                    else None,
                    "CorrectedACF_lag24": round(corrected_acf_lag24, 4)
                    if corrected_acf_lag24 is not None
                    else None,
                    "CorrectedLjungBox_pvalue": round(lb_pvalue, 4)
                    if lb_pvalue is not None
                    else None,
                    "OriginalMAE": round(original_mae, 2),
                    "CorrectedMAE": round(corrected_mae, 2),
                    "CorrectedMAERatio": round(corrected_mae_ratio, 4)
                    if math.isfinite(corrected_mae_ratio)
                    else None,
                    "MAEGuardrailStatus": mae_guardrail_status,
                    "IsBestAutocorrelationReduction": "NO",
                    "InterpretationNote": (
                        "Corrector AR de residuos estimado con split temporal interno; "
                        "sirve como diagnostico de memoria residual y no sustituye una "
                        "validacion out-of-sample completa del modelo base."
                    ),
                }
            )

        group_rows = rows[group_start:]
        if group_rows:
            eligible_rows = [
                row
                for row in group_rows
                if row["MAEGuardrailStatus"] == "OK"
                and row["CorrectedMaxAbsACF_EvalLags"] is not None
                and row["OriginalMaxAbsACF_EvalLags"] is not None
                and row["CorrectedMaxAbsACF_EvalLags"] <= row["OriginalMaxAbsACF_EvalLags"]
            ]
            selectable_rows = eligible_rows or group_rows
            best_row = min(
                selectable_rows,
                key=lambda row: (
                    math.inf
                    if row["ResidualCorrectionScore"] is None
                    else row["ResidualCorrectionScore"],
                    math.inf
                    if row["CorrectedMaxAbsACF_EvalLags"] is None
                    else row["CorrectedMaxAbsACF_EvalLags"],
                    int(row.get("CandidateLagCount", 999)),
                    str(row.get("CandidateResidualLags", "")),
                ),
            )
            best_row["IsBestAutocorrelationReduction"] = "SI"

    return rows


def load_predictions_bundle(*_: Any, **__: Any) -> Any:
    raise NotImplementedError(
        "Las predicciones persistidas por familia se implementaran a partir de 06_baselines.ipynb."
    )


__all__ = [
    "ESIOS_SERIES",
    "MONTH_NAMES_ES",
    "NOTEBOOK_SEQUENCE",
    "OPEN_METEO_HOURLY_VARIABLES",
    "OperationalPredictionSettings",
    "ProjectSettings",
    "SERIES_SEMANTICS",
    "WEEKDAY_NAMES_ES",
    "build_ingestion_validation_rows",
    "build_autoregressive_residual_correction_rows",
    "build_footer_markdown",
    "build_joint_hourly_dataset",
    "build_energy_semantics_audit_rows",
    "build_modeling_family_rows",
    "build_temporal_contract_rows",
    "build_weather_feature_rows",
    "build_walk_forward_evaluation_windows",
    "build_derived_analytics_rows",
    "build_open_meteo_rows",
    "build_dashboard_prediction_payload",
    "build_prediction_time_index",
    "build_records_profile_rows",
    "build_scope_limit_rows",
    "build_source_overview_rows",
    "build_strategy_rows",
    "checkpoint_exists",
    "compute_ingestion_window",
    "cosine_latitude_weights",
    "dedupe_rows",
    "derive_relative_humidity",
    "download_real_ingestion_inputs",
    "download_recent_api_smoke",
    "duplicate_count",
    "display_table",
    "ensure_runtime_dirs",
    "expected_energy_raw_rows_per_hour",
    "extract_esios_raw_rows",
    "extract_open_meteo_historical_rows",
    "extract_open_meteo_raw_rows",
    "fetch_esios_indicator_payload",
    "fetch_open_meteo_historical_payload",
    "fetch_open_meteo_run_payload",
    "fetch_omie_file",
    "filter_rows_by_iso_date_window",
    "floor_to_hour_iso",
    "infer_esios_issue_time_utc",
    "initialize_database",
    "iter_date_range",
    "load_env_file",
    "load_notebook_artifact",
    "load_predictions_bundle",
    "load_prediction_settings",
    "load_settings",
    "load_clean_checkpoint",
    "load_descriptive_checkpoint",
    "load_temporal_analysis_checkpoint",
    "load_modeling_dataset",
    "load_baselines_bundle",
    "load_statistical_models_bundle",
    "load_prophet_models_bundle",
    "load_boosting_models_bundle",
    "load_sequential_models_bundle",
    "load_hybrid_models_bundle",
    "load_model_comparison_bundle",
    "load_net_load_duck_curve_bundle",
    "load_open_meteo_json_file",
    "load_residual_price_bundle",
    "load_conclusions_summary",
    "mean",
    "normalize_open_meteo_hour",
    "open_sqlite_connection",
    "parse_iso_datetime",
    "parse_iso_date",
    "peninsular_calendar_features",
    "prepare_stationary_lagged_transfer_frame",
    "project_root",
    "project_summary_payload",
    "request_bytes",
    "request_json",
    "records_shape",
    "resolve_modeling_window",
    "resolve_prediction_target_date",
    "save_notebook_artifact",
    "select_walk_forward_test_rows",
    "validate_statistical_candidate_coverage",
    "invert_stationary_prediction_values",
    "walk_forward_protocol_metadata",
    "season_from_month",
    "standardize_energy_rows",
    "standardize_weather_rows",
    "strip_deprecated_open_meteo_hourly_fields",
    "subtract_calendar_months",
    "simulate_duck_curve_bess",
    "temporal_tuning_split_indices",
    "to_timezone_iso",
    "to_utc_iso",
    "weather_point_offsets",
    "write_dashboard_prediction_exports",
]
