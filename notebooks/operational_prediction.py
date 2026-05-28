from __future__ import annotations

import json
import math
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from .utils import (
        OPEN_METEO_HOURLY_VARIABLES,
        build_prediction_time_index,
        derive_relative_humidity,
        extract_esios_raw_rows,
        fetch_esios_indicator_payload,
        fetch_open_meteo_run_payload,
        initialize_database,
        load_model_comparison_bundle,
        load_prediction_settings,
        load_settings,
        open_sqlite_connection,
        parse_point_label,
        peninsular_calendar_features,
        project_root,
        resolve_prediction_target_date,
        save_notebook_artifact,
        standardize_energy_rows,
        write_dashboard_prediction_exports,
    )
except ImportError:  # pragma: no cover - notebook local import path
    from utils import (  # type: ignore
        OPEN_METEO_HOURLY_VARIABLES,
        build_prediction_time_index,
        derive_relative_humidity,
        extract_esios_raw_rows,
        fetch_esios_indicator_payload,
        fetch_open_meteo_run_payload,
        initialize_database,
        load_model_comparison_bundle,
        load_prediction_settings,
        load_settings,
        open_sqlite_connection,
        parse_point_label,
        peninsular_calendar_features,
        project_root,
        resolve_prediction_target_date,
        save_notebook_artifact,
        standardize_energy_rows,
        write_dashboard_prediction_exports,
    )


NOTEBOOK_KEY = "16_prediccion_manana"
ARTIFACT_NAME = "prediccion_manana_bundle"
DASHBOARD_LATEST_FILENAME = "prediction_dashboard_latest.json"
FORECAST_SOURCE_ESIOS = "esios"
FORECAST_SOURCE_OWN = "modelos_propios"
FORECAST_SOURCE_RESIDUAL = "residual"
OPERATIONAL_MODELS_DIR_ENV = "OPERATIONAL_MODELS_DIR"
OPERATIONAL_MODELS_MANIFEST_FILENAME = "manifest.json"

TARGET_FORECAST_SERIES: dict[str, dict[str, str | int]] = {
    "demanda": {"indicator_id": 460, "logical_name": "demand_forecast"},
    "eolica": {"indicator_id": 541, "logical_name": "wind_forecast"},
    "solar": {"indicator_id": 542, "logical_name": "solar_pv_forecast"},
}

TARGET_ACTUAL_SERIES: dict[str, dict[str, str | int]] = {
    "demanda": {"indicator_id": 1293, "logical_name": "demand_real_peninsular"},
    "eolica": {"indicator_id": 551, "logical_name": "wind_real_peninsular"},
    "solar": {"indicator_id": 1295, "logical_name": "solar_pv_real_peninsular"},
}


def validate_forecast_source(forecast_source: str) -> str:
    normalized = str(forecast_source).strip().lower()
    valid_sources = {FORECAST_SOURCE_ESIOS, FORECAST_SOURCE_OWN, FORECAST_SOURCE_RESIDUAL}
    if normalized not in valid_sources:
        raise ValueError(
            "forecast_source debe ser "
            f"'{FORECAST_SOURCE_ESIOS}', '{FORECAST_SOURCE_OWN}' o '{FORECAST_SOURCE_RESIDUAL}'."
        )
    return normalized


def filter_residual_prediction_rows(
    prediction_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    return [row for row in prediction_rows if str(row.get("Strategy")) == "residual"]


def resolve_operational_models_dir() -> Path:
    raw_value = os.getenv(OPERATIONAL_MODELS_DIR_ENV, "./data/operational_models")
    output_dir = Path(raw_value)
    if not output_dir.is_absolute():
        output_dir = (project_root() / output_dir).resolve()
    return output_dir


def load_operational_model_manifest() -> dict[str, Any]:
    manifest_path = resolve_operational_models_dir() / OPERATIONAL_MODELS_MANIFEST_FILENAME
    if not manifest_path.exists():
        raise RuntimeError(
            "No existe data/operational_models/manifest.json. Ejecuta primero scripts/train_operational_models.py."
        )
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def history_window_for_features(target_date: date) -> tuple[str, str]:
    start_date = target_date - timedelta(days=10)
    end_date = target_date
    return start_date.isoformat(), end_date.isoformat()


def shift_utc_timestamp(value: str, *, hours: int) -> str:
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    shifted = parsed.astimezone(timezone.utc) - timedelta(hours=hours)
    return shifted.isoformat()


def is_supported_fixed_holiday(local_date: date) -> bool:
    return (local_date.month, local_date.day) in {
        (1, 1),
        (1, 6),
        (5, 1),
        (8, 15),
        (10, 12),
        (11, 1),
        (12, 6),
        (12, 8),
        (12, 25),
    }


def enrich_weather_feature_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    enriched_rows: list[dict[str, Any]] = []
    for row in rows:
        enriched = dict(row)
        temperature = float(enriched["temperature_2m"])
        dew_point = float(enriched["dew_point_2m"])
        enriched["relative_humidity"] = round(
            float(enriched.get("relative_humidity", derive_relative_humidity(temperature, dew_point))),
            2,
        )
        enriched["hdd_forecast"] = round(max(0.0, 18.0 - temperature), 2)
        enriched["cdd_forecast"] = round(max(0.0, temperature - 22.0), 2)
        enriched_rows.append(enriched)
    return enriched_rows


def fetch_live_energy_history_rows(
    settings: Any,
    *,
    start_date: str,
    end_date: str,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    if not settings.esios_api_key:
        raise RuntimeError("ESIOS_API_KEY es obligatorio para reconstruir features operativas.")

    raw_rows: list[dict[str, Any]] = []
    catalog = {**TARGET_FORECAST_SERIES, **TARGET_ACTUAL_SERIES}
    for series in catalog.values():
        payload = fetch_esios_indicator_payload(
            int(series["indicator_id"]),
            start_date=start_date,
            end_date=end_date,
            settings=settings,
        )
        raw_rows.extend(
            extract_esios_raw_rows(
                payload,
                logical_name=str(series["logical_name"]),
                timezone_name=settings.peninsular_timezone,
            )
        )
    return standardize_energy_rows(raw_rows, settings)


def build_family_lookup(
    rows: list[dict[str, Any]],
    *,
    family: str,
) -> dict[tuple[str, str], float]:
    return {
        (str(row["Target"]), str(row["valid_time_utc"])): float(row["value_mw"])
        for row in rows
        if str(row.get("Familia", "")).strip().lower() == family
    }


def lookup_history_value(
    *,
    target: str,
    valid_time_utc: str,
    actual_lookup: dict[tuple[str, str], float],
    official_lookup: dict[tuple[str, str], float],
) -> float | None:
    actual_value = actual_lookup.get((target, valid_time_utc))
    if actual_value is not None:
        return float(actual_value)
    official_value = official_lookup.get((target, valid_time_utc))
    if official_value is not None:
        return float(official_value)
    return None


def lookup_first_available_history(
    *,
    target: str,
    anchor_time_utc: str,
    candidate_hours: list[int],
    actual_lookup: dict[tuple[str, str], float],
    official_lookup: dict[tuple[str, str], float],
) -> float | None:
    for lag_hours in candidate_hours:
        value = lookup_history_value(
            target=target,
            valid_time_utc=shift_utc_timestamp(anchor_time_utc, hours=lag_hours),
            actual_lookup=actual_lookup,
            official_lookup=official_lookup,
        )
        if value is not None:
            return value
    return None


def lookup_baseline_error(
    *,
    target: str,
    anchor_time_utc: str,
    candidate_hours: list[int],
    actual_lookup: dict[tuple[str, str], float],
    official_lookup: dict[tuple[str, str], float],
) -> float:
    for lag_hours in candidate_hours:
        history_time = shift_utc_timestamp(anchor_time_utc, hours=lag_hours)
        history_actual = actual_lookup.get((target, history_time))
        history_forecast = official_lookup.get((target, history_time))
        if history_actual is not None and history_forecast is not None:
            return round(float(history_actual) - float(history_forecast), 2)
        if history_forecast is not None:
            return 0.0
    return 0.0


def build_historical_residual_lookup(
    actual_lookup: dict[tuple[str, str], float],
    official_lookup: dict[tuple[str, str], float],
    *,
    strategies: list[str],
) -> dict[tuple[str, str, str], float]:
    residual_lookup: dict[tuple[str, str, str], float] = {}
    for target, valid_time_utc in sorted(actual_lookup):
        actual_value = actual_lookup.get((target, valid_time_utc))
        official_value = official_lookup.get((target, valid_time_utc))
        if actual_value is None or official_value is None:
            continue
        residual = round(float(actual_value) - float(official_value), 2)
        for strategy in strategies:
            residual_lookup[(target, strategy, valid_time_utc)] = residual
    return residual_lookup


def apply_autoregressive_residual_correction(
    *,
    target: str,
    strategy: str,
    predicted_values: list[float],
    feature_frame: pd.DataFrame,
    correction: dict[str, Any] | None,
    historical_residual_lookup: dict[tuple[str, str, str], float],
) -> list[float]:
    if not correction:
        return [round(float(value), 2) for value in predicted_values]

    raw_lag_hours = correction.get("lag_hours_list", correction.get("lag_hours", 0))
    if isinstance(raw_lag_hours, (list, tuple)):
        lag_hours_list = [int(value) for value in raw_lag_hours if int(value) > 0]
    else:
        lag_hours_list = [int(raw_lag_hours)] if int(raw_lag_hours) > 0 else []
    raw_coefficients = correction.get("coefficient_by_lag") or {}
    if raw_coefficients:
        coefficient_by_lag = {
            str(lag): float(raw_coefficients.get(str(lag), 0.0))
            for lag in lag_hours_list
        }
    else:
        coefficient = float(correction.get("coefficient", 0.0))
        coefficient_by_lag = {str(lag): coefficient for lag in lag_hours_list}
    if not lag_hours_list or all(coefficient == 0.0 for coefficient in coefficient_by_lag.values()):
        return [round(float(value), 2) for value in predicted_values]

    estimated_residual_by_time: dict[str, float] = {}
    corrected_values: list[float] = []
    target_times = feature_frame["TargetTimeUTC"].astype(str).tolist()
    for target_time_utc, base_prediction in zip(target_times, predicted_values, strict=True):
        estimated_residual = 0.0
        for lag_hours in lag_hours_list:
            lag_time = shift_utc_timestamp(target_time_utc, hours=lag_hours)
            lagged_residual = estimated_residual_by_time.get(lag_time)
            if lagged_residual is None:
                lagged_residual = historical_residual_lookup.get((target, strategy, lag_time), 0.0)
            estimated_residual += coefficient_by_lag.get(str(lag_hours), 0.0) * float(lagged_residual)
        corrected_values.append(round(float(base_prediction) + estimated_residual, 2))
        estimated_residual_by_time[target_time_utc] = estimated_residual
    return corrected_values


def apply_physical_prediction_constraints(
    *,
    target: str,
    predicted_values: list[float],
    feature_frame: pd.DataFrame,
) -> list[float]:
    constrained_values: list[float] = []
    for idx, value in enumerate(predicted_values):
        constrained_value = max(0.0, float(value))
        if target == "solar":
            feature_row = feature_frame.iloc[idx]
            is_daylight = bool(int(feature_row.get("is_daylight_hour", 0)))
            shortwave = float(feature_row.get("shortwave_radiation", 0.0))
            if not is_daylight or shortwave <= 0.0:
                constrained_value = 0.0
        constrained_values.append(round(constrained_value, 2))
    return constrained_values


def adapt_feature_frame_for_strategy(
    *,
    target: str,
    strategy: str,
    feature_frame: pd.DataFrame,
    actual_lookup: dict[tuple[str, str], float],
    official_lookup: dict[tuple[str, str], float],
) -> pd.DataFrame:
    if strategy != "residual":
        return feature_frame

    adapted_frame = feature_frame.copy()
    candidate_hours_by_column = {
        "lag_1h_seq_safe": [1, 24, 48, 168],
        "lag_2h_seq_safe": [2, 24, 48, 168],
        "lag_6h_seq_safe": [6, 24, 48, 168],
    }
    for column, candidate_hours in candidate_hours_by_column.items():
        adapted_values: list[float] = []
        for target_time_utc in adapted_frame["TargetTimeUTC"].astype(str):
            residual_value = lookup_baseline_error(
                target=target,
                anchor_time_utc=target_time_utc,
                candidate_hours=candidate_hours,
                actual_lookup=actual_lookup,
                official_lookup=official_lookup,
            )
            adapted_values.append(0.0 if residual_value is None else float(residual_value))
        adapted_frame[column] = adapted_values
    return adapted_frame


def require_complete_numeric_frame(
    frame: pd.DataFrame,
    feature_columns: list[str],
    *,
    label: str,
) -> pd.DataFrame:
    working = frame[feature_columns].copy()
    for column in feature_columns:
        working[column] = pd.to_numeric(working[column], errors="coerce")
    missing_mask = working.isna()
    if missing_mask.any().any():
        first_row = int(missing_mask.any(axis=1).idxmax())
        missing_columns = [column for column in feature_columns if bool(missing_mask.loc[first_row, column])]
        sample_time = str(frame.iloc[first_row]["TargetTimePeninsular"])
        missing_label = ", ".join(missing_columns[:5])
        raise RuntimeError(
            f"Faltan features operativas para {label} en {sample_time}: {missing_label}."
        )
    return working


def build_target_feature_frame(
    *,
    target: str,
    settings: Any,
    time_index: list[dict[str, Any]],
    actual_lookup: dict[tuple[str, str], float],
    official_lookup: dict[tuple[str, str], float],
    weather_lookup: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    training_start_local = datetime.fromisoformat(f"{settings.training_start}T00:00:00+00:00")
    feature_rows: list[dict[str, Any]] = []

    for hour in time_index:
        target_time_utc = str(hour["target_time_utc"])
        target_time_peninsular = str(hour["target_time_peninsular"])
        calendar = peninsular_calendar_features(
            target_time_peninsular,
            timezone_name=settings.peninsular_timezone,
        )
        weather_row = weather_lookup.get(target_time_utc)
        if weather_row is None:
            raise RuntimeError(f"Faltan features meteorologicas live para {target} en {target_time_peninsular}.")

        official_forecast_mw = official_lookup.get((target, target_time_utc))
        if official_forecast_mw is None:
            raise RuntimeError(f"Falta forecast oficial live para {target} en {target_time_peninsular}.")

        lag_24h = lookup_first_available_history(
            target=target,
            anchor_time_utc=target_time_utc,
            candidate_hours=[24, 48, 168],
            actual_lookup=actual_lookup,
            official_lookup=official_lookup,
        )
        lag_1h_seq_safe = lookup_first_available_history(
            target=target,
            anchor_time_utc=target_time_utc,
            candidate_hours=[1, 24, 48, 168],
            actual_lookup=actual_lookup,
            official_lookup=official_lookup,
        )
        lag_2h_seq_safe = lookup_first_available_history(
            target=target,
            anchor_time_utc=target_time_utc,
            candidate_hours=[2, 24, 48, 168],
            actual_lookup=actual_lookup,
            official_lookup=official_lookup,
        )
        lag_6h_seq_safe = lookup_first_available_history(
            target=target,
            anchor_time_utc=target_time_utc,
            candidate_hours=[6, 24, 48, 168],
            actual_lookup=actual_lookup,
            official_lookup=official_lookup,
        )
        lag_48h = lookup_first_available_history(
            target=target,
            anchor_time_utc=target_time_utc,
            candidate_hours=[48, 168, 24],
            actual_lookup=actual_lookup,
            official_lookup=official_lookup,
        )
        lag_168h = lookup_first_available_history(
            target=target,
            anchor_time_utc=target_time_utc,
            candidate_hours=[168, 48, 24],
            actual_lookup=actual_lookup,
            official_lookup=official_lookup,
        )

        rolling_values: list[float] = []
        for window_start, window_end in ((47, 24), (71, 48), (191, 168)):
            candidate_values: list[float] = []
            for window_offset in range(window_start, window_end - 1, -1):
                window_value = lookup_history_value(
                    target=target,
                    valid_time_utc=shift_utc_timestamp(target_time_utc, hours=window_offset),
                    actual_lookup=actual_lookup,
                    official_lookup=official_lookup,
                )
                if window_value is None:
                    candidate_values = []
                    break
                candidate_values.append(float(window_value))
            if candidate_values:
                rolling_values = candidate_values
                break

        baseline_error_lag_24h = lookup_baseline_error(
            target=target,
            anchor_time_utc=target_time_utc,
            candidate_hours=[24, 48, 168],
            actual_lookup=actual_lookup,
            official_lookup=official_lookup,
        )
        baseline_error_lag_48h = lookup_baseline_error(
            target=target,
            anchor_time_utc=target_time_utc,
            candidate_hours=[48, 168, 24],
            actual_lookup=actual_lookup,
            official_lookup=official_lookup,
        )
        baseline_error_lag_168h = lookup_baseline_error(
            target=target,
            anchor_time_utc=target_time_utc,
            candidate_hours=[168, 48, 24],
            actual_lookup=actual_lookup,
            official_lookup=official_lookup,
        )

        localized_target = datetime.fromisoformat(target_time_peninsular.replace("Z", "+00:00"))
        trend_hours_since_start = round(
            (localized_target.astimezone(timezone.utc) - training_start_local).total_seconds() / 3600,
            3,
        )
        hour_local = int(calendar["hour_local"])
        month = int(calendar["month"])
        feature_rows.append(
            {
                "Target": target,
                "TargetTimeUTC": target_time_utc,
                "TargetTimePeninsular": target_time_peninsular,
                "hour_local": hour_local,
                "weekday_index": int(calendar["weekday_index"]),
                "month": month,
                "is_weekend": int(bool(calendar["is_weekend"])),
                "is_holiday": int(is_supported_fixed_holiday(localized_target.date())),
                "is_daylight_hour": int(bool(calendar["is_daylight_hour"])),
                "hour_sin": round(math.sin(2 * math.pi * hour_local / 24.0), 6),
                "hour_cos": round(math.cos(2 * math.pi * hour_local / 24.0), 6),
                "month_sin": round(math.sin(2 * math.pi * month / 12.0), 6),
                "month_cos": round(math.cos(2 * math.pi * month / 12.0), 6),
                "trend_hours_since_start": trend_hours_since_start,
                "temperature_2m": float(weather_row["temperature_2m"]),
                "dew_point_2m": float(weather_row["dew_point_2m"]),
                "relative_humidity": float(weather_row["relative_humidity"]),
                "wind_speed_10m": float(weather_row["wind_speed_10m"]),
                "wind_speed_100m": float(weather_row["wind_speed_100m"]),
                "precipitation": float(weather_row["precipitation"]),
                "surface_pressure": float(weather_row["surface_pressure"]),
                "cloud_cover": float(weather_row["cloud_cover"]),
                "shortwave_radiation": float(weather_row["shortwave_radiation"]),
                "hdd_forecast": float(weather_row["hdd_forecast"]),
                "cdd_forecast": float(weather_row["cdd_forecast"]),
                "official_forecast_mw": float(official_forecast_mw),
                "lag_1h_seq_safe": lag_1h_seq_safe,
                "lag_2h_seq_safe": lag_2h_seq_safe,
                "lag_6h_seq_safe": lag_6h_seq_safe,
                "lag_24h": lag_24h,
                "lag_48h": lag_48h,
                "lag_168h": lag_168h,
                "rolling_mean_24h_safe": round(float(sum(rolling_values) / len(rolling_values)), 2)
                if rolling_values
                else None,
                "rolling_std_24h_safe": round(float(pd.Series(rolling_values).std(ddof=1)), 2)
                if len(rolling_values) > 1
                else None,
                "baseline_error_lag_24h": baseline_error_lag_24h,
                "baseline_error_lag_48h": baseline_error_lag_48h,
                "baseline_error_lag_168h": baseline_error_lag_168h,
            }
        )

    return pd.DataFrame(feature_rows).sort_values("TargetTimeUTC").reset_index(drop=True)


def target_window_for_api(target_date: date) -> tuple[str, str]:
    start_date = target_date - timedelta(days=1)
    end_date = target_date + timedelta(days=1)
    return start_date.isoformat(), end_date.isoformat()


def fetch_live_official_forecast_rows(
    settings: Any,
    target_date: date,
    time_index: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    if not settings.esios_api_key:
        raise RuntimeError("ESIOS_API_KEY es obligatorio para prediccion live.")

    start_date, end_date = target_window_for_api(target_date)
    raw_rows: list[dict[str, Any]] = []
    for series in TARGET_FORECAST_SERIES.values():
        payload = fetch_esios_indicator_payload(
            int(series["indicator_id"]),
            start_date=start_date,
            end_date=end_date,
            settings=settings,
        )
        raw_rows.extend(
            extract_esios_raw_rows(
                payload,
                logical_name=str(series["logical_name"]),
                timezone_name=settings.peninsular_timezone,
            )
        )

    clean_rows, quality_rows = standardize_energy_rows(raw_rows, settings)
    wanted_utc = {str(row["target_time_utc"]) for row in time_index}
    filtered_rows = [row for row in clean_rows if row["valid_time_utc"] in wanted_utc]
    return filtered_rows, quality_rows


def normalize_open_meteo_time(value: str) -> str:
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).isoformat()


def extract_weather_rows_for_target(
    payload: dict[str, Any],
    *,
    point_label: str,
    run_time_utc: str,
    wanted_utc: set[str],
) -> list[dict[str, Any]]:
    hourly = payload.get("hourly", {})
    times = hourly.get("time", [])
    rows: list[dict[str, Any]] = []
    for idx, raw_time in enumerate(times):
        valid_time_utc = normalize_open_meteo_time(raw_time)
        if valid_time_utc not in wanted_utc:
            continue

        row = {
            "Punto": point_label,
            "run_time_utc": run_time_utc,
            "valid_time_utc": valid_time_utc,
        }
        missing_required = False
        for field in OPEN_METEO_HOURLY_VARIABLES:
            values = hourly.get(field, [])
            value = values[idx] if idx < len(values) else None
            if value is None:
                missing_required = True
                break
            row[field] = float(value)
        if not missing_required:
            rows.append(row)
    return rows


def fetch_live_weather_feature_rows(
    settings: Any,
    target_date: date,
    time_index: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    wanted_utc = {str(row["target_time_utc"]) for row in time_index}
    local_time_by_utc = {
        str(row["target_time_utc"]): str(row["target_time_peninsular"])
        for row in time_index
    }
    run_time = datetime.now(timezone.utc).replace(
        hour=0,
        minute=0,
        second=0,
        microsecond=0,
    )
    forecast_days = max(2, (target_date - run_time.date()).days + 2)

    point_rows: list[dict[str, Any]] = []
    for point in settings.open_meteo_points:
        latitude, longitude = parse_point_label(point)
        payload = fetch_open_meteo_run_payload(
            latitude=latitude,
            longitude=longitude,
            run=run_time.isoformat(),
            forecast_days=forecast_days,
        )
        point_rows.extend(
            extract_weather_rows_for_target(
                payload,
                point_label=point,
                run_time_utc=run_time.isoformat(),
                wanted_utc=wanted_utc,
            )
        )

    if not point_rows:
        return []

    weather_frame = pd.DataFrame(point_rows)
    feature_frame = weather_frame.groupby("valid_time_utc", as_index=False)[
        list(OPEN_METEO_HOURLY_VARIABLES)
    ].mean()
    feature_frame["target_time_peninsular"] = feature_frame["valid_time_utc"].map(
        local_time_by_utc
    )
    point_counts = weather_frame.groupby("valid_time_utc")["Punto"].nunique()
    feature_frame["n_points"] = feature_frame["valid_time_utc"].map(point_counts)
    return enrich_weather_feature_rows(feature_frame.to_dict("records"))


def build_forecast_lookup(
    forecast_rows: list[dict[str, Any]],
) -> dict[tuple[str, str], float]:
    return {
        (str(row["Target"]), str(row["valid_time_utc"])): float(row["value_mw"])
        for row in forecast_rows
    }


def build_operational_prediction_rows(
    winner_frame: pd.DataFrame,
    time_index: list[dict[str, Any]],
    forecast_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    del winner_frame
    lookup = build_forecast_lookup(forecast_rows)
    prediction_rows: list[dict[str, Any]] = []
    missing_hours: list[str] = []

    for target in sorted(TARGET_FORECAST_SERIES):
        for hour in time_index:
            key = (target, str(hour["target_time_utc"]))
            official_forecast = lookup.get(key)
            if official_forecast is None:
                missing_hours.append(f"{target} {hour['target_time_peninsular']}")
                continue
            prediction_rows.append(
                {
                    "Target": target,
                    "Strategy": "None",
                    "ModelFamily": "modelo ESIOS",
                    "ModelSourceNotebook": "ESIOS",
                    "TargetTimeUTC": str(hour["target_time_utc"]),
                    "TargetTimePeninsular": str(hour["target_time_peninsular"]),
                    "PredictedMW": official_forecast,
                    "OfficialForecastMW": official_forecast,
                    "OperationalSource": "esios_live_forecast_bridge",
                    "ModelInferenceStatus": "not_applicable",
                }
            )

    if missing_hours:
        sample = "; ".join(missing_hours[:5])
        raise RuntimeError(f"Faltan horas del forecast oficial live: {sample}")

    return append_derived_prediction_rows(prediction_rows)


class SmallLSTMRegressor:  # pragma: no cover - exercised through runtime inference
    def __init__(self, input_size: int, hidden_size: int, num_layers: int = 1, dropout: float = 0.0):
        import torch.nn as nn

        effective_dropout = dropout if num_layers > 1 else 0.0
        self.module = nn.Sequential()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=effective_dropout,
        )
        self.head = nn.Linear(hidden_size, 1)

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.lstm.load_state_dict(
            {key.removeprefix("lstm."): value for key, value in state_dict.items() if key.startswith("lstm.")}
        )
        self.head.load_state_dict(
            {key.removeprefix("head."): value for key, value in state_dict.items() if key.startswith("head.")}
        )

    def eval(self) -> None:
        self.lstm.eval()
        self.head.eval()

    def __call__(self, inputs):
        outputs, _ = self.lstm(inputs)
        last_hidden = outputs[:, -1, :]
        return self.head(last_hidden)


def resolve_artifact_path(manifest: dict[str, Any], artifact_key: str) -> Path:
    artifact = manifest["artifacts"][artifact_key]
    model_path = Path(str(artifact["model_path"]).replace("\\", "/"))
    if model_path.is_absolute():
        return model_path
    return resolve_operational_models_dir() / model_path


def predict_lightgbm_frame(
    *,
    artifact: dict[str, Any],
    feature_frame: pd.DataFrame,
    manifest: dict[str, Any],
) -> list[float]:
    from lightgbm import Booster

    feature_columns = list(artifact["feature_columns"])
    X_frame = require_complete_numeric_frame(
        feature_frame,
        feature_columns,
        label=f"{artifact['target']} {artifact['strategy']} {artifact['model_family']}",
    )
    booster = Booster(model_file=str(resolve_artifact_path(manifest, str(artifact["artifact_key"]))))
    native_predictions = booster.predict(X_frame).tolist()
    if bool(artifact.get("requires_official_forecast", False)):
        base = pd.to_numeric(feature_frame["official_forecast_mw"], errors="raise").tolist()
        return [round(float(base[idx]) + float(native_predictions[idx]), 2) for idx in range(len(native_predictions))]
    return [round(float(value), 2) for value in native_predictions]


def predict_lstm_frame(
    *,
    artifact: dict[str, Any],
    feature_frame: pd.DataFrame,
    manifest: dict[str, Any],
) -> list[float]:
    import numpy as np
    import torch

    checkpoint = torch.load(
        resolve_artifact_path(manifest, str(artifact["artifact_key"])),
        map_location="cpu",
    )
    feature_columns = list(checkpoint["feature_columns"])
    X_frame = require_complete_numeric_frame(
        feature_frame,
        feature_columns,
        label=f"{artifact['target']} {artifact['strategy']} {artifact['model_family']}",
    )
    feature_mean = pd.Series(checkpoint["feature_mean"], dtype=float)
    feature_std = pd.Series(checkpoint["feature_std"], dtype=float).replace(0.0, 1.0).fillna(1.0)
    scaled_frame = ((X_frame - feature_mean[feature_columns]) / feature_std[feature_columns]).fillna(0.0)
    scaled_values = scaled_frame.to_numpy(dtype=np.float32)
    window_hours = int(checkpoint["window_hours"])

    sequences: list[np.ndarray] = []
    for end_idx in range(len(scaled_values)):
        start_idx = max(0, end_idx - window_hours + 1)
        sequence = scaled_values[start_idx : end_idx + 1]
        pad_count = window_hours - len(sequence)
        if pad_count > 0:
            pad_values = np.repeat(sequence[:1], pad_count, axis=0)
            sequence = np.vstack([pad_values, sequence])
        sequences.append(sequence)

    model_config = dict(checkpoint["model_config"])
    model = SmallLSTMRegressor(
        input_size=len(feature_columns),
        hidden_size=int(model_config["hidden_size"]),
        num_layers=int(model_config.get("num_layers", 1)),
        dropout=float(model_config.get("dropout", 0.0)),
    )
    model.load_state_dict(dict(checkpoint["state_dict"]))
    model.eval()
    with torch.no_grad():
        inputs = torch.tensor(np.asarray(sequences, dtype=np.float32), dtype=torch.float32)
        scaled_predictions = model(inputs).view(-1).cpu().numpy()

    target_mean = float(checkpoint["target_mean"])
    target_std = float(checkpoint["target_std"])
    native_predictions = [(float(value) * target_std) + target_mean for value in scaled_predictions]
    if bool(artifact.get("requires_official_forecast", False)):
        base = pd.to_numeric(feature_frame["official_forecast_mw"], errors="raise").tolist()
        return [round(float(base[idx]) + float(native_predictions[idx]), 2) for idx in range(len(native_predictions))]
    return [round(float(value), 2) for value in native_predictions]


def predict_values_from_artifact(
    *,
    artifact_key: str,
    feature_frame: pd.DataFrame,
    manifest: dict[str, Any],
    prediction_cache: dict[str, list[float]],
) -> list[float]:
    cached = prediction_cache.get(artifact_key)
    if cached is not None:
        return cached

    artifact = dict(manifest["artifacts"][artifact_key])
    serialization_format = str(artifact["serialization_format"])
    if serialization_format == "lightgbm_text":
        values = predict_lightgbm_frame(
            artifact=artifact,
            feature_frame=feature_frame,
            manifest=manifest,
        )
    elif serialization_format == "torch_checkpoint":
        values = predict_lstm_frame(
            artifact=artifact,
            feature_frame=feature_frame,
            manifest=manifest,
        )
    elif serialization_format == "hybrid_recipe_json":
        component_values = []
        for component_key in artifact["component_artifact_keys"]:
            component_values.append(
                predict_values_from_artifact(
                    artifact_key=str(component_key),
                    feature_frame=feature_frame,
                    manifest=manifest,
                    prediction_cache=prediction_cache,
                )
            )
        weights = dict(artifact["component_weights"])
        values = [
            round(
                float(weights["component_a"]) * float(component_values[0][idx])
                + float(weights["component_b"]) * float(component_values[1][idx]),
                2,
            )
            for idx in range(len(feature_frame))
        ]
    else:
        raise RuntimeError(f"Formato de artifact operativo no soportado: {serialization_format}.")

    prediction_cache[artifact_key] = values
    return values


def build_own_model_prediction_rows(
    winner_frame: pd.DataFrame,
    time_index: list[dict[str, Any]],
    forecast_rows: list[dict[str, Any]],
    weather_rows: list[dict[str, Any]],
    *,
    settings: Any,
    target_date: date,
) -> list[dict[str, Any]]:
    manifest = load_operational_model_manifest()
    start_date, end_date = history_window_for_features(target_date)
    history_rows, _ = fetch_live_energy_history_rows(
        settings,
        start_date=start_date,
        end_date=end_date,
    )
    actual_lookup = build_family_lookup(history_rows, family="real")
    official_lookup = build_family_lookup(history_rows + forecast_rows, family="forecast_oficial")
    weather_lookup = {
        str(row["valid_time_utc"]): dict(row)
        for row in enrich_weather_feature_rows(list(weather_rows))
    }
    feature_frames = {
        target: build_target_feature_frame(
            target=target,
            settings=settings,
            time_index=time_index,
            actual_lookup=actual_lookup,
            official_lookup=official_lookup,
            weather_lookup=weather_lookup,
        )
        for target in sorted(TARGET_FORECAST_SERIES)
    }
    winner_lookup = {
        (str(row["Target"]), str(row["Strategy"])): dict(row)
        for row in winner_frame.to_dict("records")
    }
    strategies = sorted({str(route["strategy"]) for route in manifest["routes"]})
    historical_residual_lookup = build_historical_residual_lookup(
        actual_lookup,
        official_lookup,
        strategies=strategies,
    )
    prediction_cache: dict[str, list[float]] = {}
    prediction_rows: list[dict[str, Any]] = []

    for route in sorted(
        manifest["routes"],
        key=lambda item: (str(item["target"]), str(item["strategy"])),
    ):
        target = str(route["target"])
        strategy = str(route["strategy"])
        winner_row = winner_lookup.get((target, strategy), {})
        feature_frame = adapt_feature_frame_for_strategy(
            target=target,
            strategy=strategy,
            feature_frame=feature_frames[target],
            actual_lookup=actual_lookup,
            official_lookup=official_lookup,
        )
        predicted_values = predict_values_from_artifact(
            artifact_key=str(route["artifact_key"]),
            feature_frame=feature_frame,
            manifest=manifest,
            prediction_cache=prediction_cache,
        )
        correction = route.get("residual_correction")
        predicted_values = apply_autoregressive_residual_correction(
            target=target,
            strategy=strategy,
            predicted_values=predicted_values,
            feature_frame=feature_frame,
            correction=correction if isinstance(correction, dict) else None,
            historical_residual_lookup=historical_residual_lookup,
        )
        predicted_values = apply_physical_prediction_constraints(
            target=target,
            predicted_values=predicted_values,
            feature_frame=feature_frame,
        )
        inference_status = (
            "artifact_loaded_ar_residual_corrected"
            if isinstance(correction, dict)
            else "artifact_loaded"
        )
        for idx, (_, feature_row) in enumerate(feature_frame.iterrows()):
            prediction_rows.append(
                {
                    "Target": target,
                    "Strategy": strategy,
                    "ModelFamily": str(route["winner_model_family"]),
                    "ModelSourceNotebook": str(
                        winner_row.get("SourceNotebook", route["winner_source_notebook"])
                    ),
                    "TargetTimeUTC": str(feature_row["TargetTimeUTC"]),
                    "TargetTimePeninsular": str(feature_row["TargetTimePeninsular"]),
                    "PredictedMW": round(float(predicted_values[idx]), 2),
                    "OfficialForecastMW": round(float(feature_row["official_forecast_mw"]), 2),
                    "OperationalSource": "own_model_operational_inference",
                    "ModelInferenceStatus": inference_status,
                }
            )

    return append_derived_prediction_rows(prediction_rows)


def append_derived_prediction_rows(
    prediction_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    component_frame = pd.DataFrame(prediction_rows)
    if component_frame.empty:
        return prediction_rows

    component_frame = component_frame[
        component_frame["Target"].isin(["demanda", "solar", "eolica"])
    ].copy()
    component_frame["PredictedMW"] = component_frame["PredictedMW"].astype(float)
    component_frame["TargetTimeUTC"] = component_frame["TargetTimeUTC"].astype(str)
    component_frame["TargetTimePeninsular"] = component_frame["TargetTimePeninsular"].astype(
        str
    )

    pivot_frame = (
        component_frame.pivot_table(
            index=["Strategy", "TargetTimeUTC", "TargetTimePeninsular"],
            columns="Target",
            values="PredictedMW",
            aggfunc="first",
        )
        .reset_index()
        .rename_axis(None, axis=1)
    )
    required_targets = {"demanda", "solar", "eolica"}
    missing_targets = required_targets.difference(pivot_frame.columns)
    if missing_targets:
        missing = ", ".join(sorted(missing_targets))
        raise RuntimeError(
            f"No se pueden derivar metricas operativas porque faltan targets base: {missing}"
        )

    derived_rows: list[dict[str, Any]] = []
    for _, row in pivot_frame.sort_values(["Strategy", "TargetTimeUTC"]).iterrows():
        strategy_component_frame = component_frame[
            component_frame["Strategy"] == row["Strategy"]
        ]
        model_families = set(strategy_component_frame["ModelFamily"].dropna().astype(str))
        if model_families == {"modelo ESIOS"}:
            derived_model_family = "modelo ESIOS"
            derived_model_source = "ESIOS"
        else:
            derived_model_family = "identity"
            derived_model_source = "13_net_load_y_duck_curve"
        demand_mw = float(row["demanda"])
        solar_mw = float(row["solar"])
        wind_mw = float(row["eolica"])
        renewable_supply_mw = solar_mw + wind_mw
        coverage_pct = 0.0 if demand_mw == 0 else 100.0 * renewable_supply_mw / demand_mw
        derived_rows.append(
            {
                "Target": "net_load",
                "Strategy": str(row["Strategy"]),
                "ModelFamily": derived_model_family,
                "ModelSourceNotebook": derived_model_source,
                "TargetTimeUTC": str(row["TargetTimeUTC"]),
                "TargetTimePeninsular": str(row["TargetTimePeninsular"]),
                "PredictedMW": round(demand_mw - renewable_supply_mw, 2),
                "OfficialForecastMW": None,
                "OperationalSource": "derived_from_component_forecasts",
                "ModelInferenceStatus": "derived_from_component_forecasts",
                "DemandMW": round(demand_mw, 2),
                "SolarMW": round(solar_mw, 2),
                "WindMW": round(wind_mw, 2),
                "RenewableSupplyMW": round(renewable_supply_mw, 2),
                "CoveragePct": round(coverage_pct, 2),
                "CoveragePctCapped": round(min(100.0, coverage_pct), 2),
            }
        )

    return prediction_rows + derived_rows


def build_daily_prediction_summary_rows(
    prediction_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    frame = pd.DataFrame(prediction_rows)
    if frame.empty:
        return []

    net_load_frame = frame[frame["Target"] == "net_load"].copy()
    if net_load_frame.empty:
        return []

    net_load_frame["PredictedMW"] = net_load_frame["PredictedMW"].astype(float)
    net_load_frame["RenewableSupplyMW"] = pd.to_numeric(
        net_load_frame.get("RenewableSupplyMW"),
        errors="coerce",
    )
    net_load_frame["CoveragePct"] = pd.to_numeric(
        net_load_frame.get("CoveragePct"),
        errors="coerce",
    )
    net_load_frame["CoveragePctCapped"] = pd.to_numeric(
        net_load_frame.get("CoveragePctCapped"),
        errors="coerce",
    )
    net_load_frame["TargetTimePeninsular"] = pd.to_datetime(
        net_load_frame["TargetTimePeninsular"]
    )

    summary_rows: list[dict[str, Any]] = []
    for strategy, strategy_frame in net_load_frame.groupby("Strategy", sort=True):
        peak_index = strategy_frame["PredictedMW"].idxmax()
        peak_hour = strategy_frame.loc[peak_index, "TargetTimePeninsular"]
        summary_rows.append(
            {
                "Strategy": str(strategy),
                "NetLoadMeanMW": round(float(strategy_frame["PredictedMW"].mean()), 2),
                "NetLoadMinMW": round(float(strategy_frame["PredictedMW"].min()), 2),
                "NetLoadMaxMW": round(float(strategy_frame["PredictedMW"].max()), 2),
                "RenewableSupplyMeanMW": round(
                    float(strategy_frame["RenewableSupplyMW"].mean()),
                    2,
                ),
                "CoverageMeanPct": round(float(strategy_frame["CoveragePct"].mean()), 2),
                "CoverageMaxPct": round(float(strategy_frame["CoveragePct"].max()), 2),
                "CoverageCappedMeanPct": round(
                    float(strategy_frame["CoveragePctCapped"].mean()),
                    2,
                ),
                "HoursCoverageAbove50": int((strategy_frame["CoveragePct"] >= 50.0).sum()),
                "HoursCoverageAbove80": int((strategy_frame["CoveragePct"] >= 80.0).sum()),
                "HoursCoverageAbove100": int((strategy_frame["CoveragePct"] >= 100.0).sum()),
                "HoursNetLoadBelowZero": int((strategy_frame["PredictedMW"] < 0.0).sum()),
                "PeakNetLoadHourPeninsular": peak_hour.strftime("%Y-%m-%d %H:%M"),
            }
        )
    return summary_rows


def generate_operational_prediction(
    target_date: date | None = None,
    *,
    force_live: bool = True,
    forecast_source: str = FORECAST_SOURCE_ESIOS,
) -> dict[str, Any]:
    settings = load_settings()
    prediction_settings = load_prediction_settings()
    resolved_forecast_source = validate_forecast_source(forecast_source)
    resolved_target_date = target_date or resolve_prediction_target_date(
        prediction_settings,
        timezone_name=settings.peninsular_timezone,
    )
    generated_at = datetime.now(timezone.utc)

    if force_live and not prediction_settings.prediction_use_live_apis:
        raise RuntimeError(
            "PREDICTION_USE_LIVE_APIS debe estar activo para la prediccion operativa."
        )

    time_index = build_prediction_time_index(
        resolved_target_date,
        horizon_hours=prediction_settings.prediction_horizon_hours,
        timezone_name=settings.peninsular_timezone,
    )

    connection = open_sqlite_connection(settings)
    try:
        initialize_database(connection)
        comparison_bundle = load_model_comparison_bundle(connection)
        if comparison_bundle is None:
            raise RuntimeError(
                "Ejecuta primero notebooks/12_comparacion_modelos.ipynb para tener comparacion_modelos_bundle."
            )

        winner_frame = pd.DataFrame(comparison_bundle["winner_rows"]).copy()
        live_forecast_rows, energy_quality_rows = fetch_live_official_forecast_rows(
            settings,
            resolved_target_date,
            time_index,
        )
        live_weather_rows = fetch_live_weather_feature_rows(
            settings,
            resolved_target_date,
            time_index,
        )
        if resolved_forecast_source == FORECAST_SOURCE_ESIOS:
            prediction_rows = build_operational_prediction_rows(
                winner_frame,
                time_index,
                live_forecast_rows,
            )
            operational_note = (
                "PredictedMW usa ESIOS forecast live como puente operativo "
                "para las tres series base y luego deriva net load y coberturas."
            )
        else:
            prediction_rows = build_own_model_prediction_rows(
                winner_frame,
                time_index,
                live_forecast_rows,
                live_weather_rows,
                settings=settings,
                target_date=resolved_target_date,
            )
            if resolved_forecast_source == FORECAST_SOURCE_RESIDUAL:
                prediction_rows = filter_residual_prediction_rows(prediction_rows)
                operational_note = (
                    "PredictedMW usa solo los artifacts serializados de los modelos residuales; "
                    "cada prediccion corrige el forecast oficial ESIOS."
                )
            else:
                operational_note = (
                    "PredictedMW usa los artifacts serializados de los 6 modelos ganadores; "
                    "las estrategias residuales siguen corrigiendo el forecast oficial ESIOS."
                )
        daily_summary_rows = build_daily_prediction_summary_rows(prediction_rows)
        export_paths = write_dashboard_prediction_exports(
            prediction_rows,
            target_date=resolved_target_date,
            output_dir=prediction_settings.prediction_output_dir,
            horizon_hours=prediction_settings.prediction_horizon_hours,
            timezone_name=settings.peninsular_timezone,
            daily_summary_rows=daily_summary_rows,
            forecast_source=resolved_forecast_source,
        )

        bundle = {
            "notebook_key": NOTEBOOK_KEY,
            "artifact_name": ARTIFACT_NAME,
            "target_date": resolved_target_date.isoformat(),
            "generated_at_utc": generated_at.isoformat(),
            "forecast_source": resolved_forecast_source,
            "prediction_settings": {
                "PREDICTION_MODE": prediction_settings.prediction_mode,
                "PREDICTION_TARGET_DATE": (
                    prediction_settings.prediction_target_date.isoformat()
                    if prediction_settings.prediction_target_date
                    else ""
                ),
                "PREDICTION_HORIZON_HOURS": prediction_settings.prediction_horizon_hours,
                "PREDICTION_OUTPUT_DIR": str(prediction_settings.prediction_output_dir),
                "PREDICTION_USE_LIVE_APIS": prediction_settings.prediction_use_live_apis,
            },
            "dashboard_latest_json": export_paths["latest_json"],
            "dashboard_latest_filename": DASHBOARD_LATEST_FILENAME,
            "export_paths": export_paths,
            "winner_rows": winner_frame.to_dict("records"),
            "prediction_rows": prediction_rows,
            "daily_summary_rows": daily_summary_rows,
            "live_energy_quality_rows": energy_quality_rows,
            "live_weather_feature_rows": live_weather_rows,
            "operational_note": operational_note,
        }
        save_notebook_artifact(connection, NOTEBOOK_KEY, ARTIFACT_NAME, bundle)
        return bundle
    finally:
        connection.close()


def load_latest_prediction_payload(
    *,
    output_dir: Path | None = None,
) -> dict[str, Any] | None:
    prediction_settings = load_prediction_settings()
    resolved_output_dir = output_dir or prediction_settings.prediction_output_dir
    latest_json_path = Path(resolved_output_dir) / DASHBOARD_LATEST_FILENAME
    if not latest_json_path.exists():
        return None
    return json.loads(latest_json_path.read_text(encoding="utf-8"))


__all__ = [
    "ARTIFACT_NAME",
    "DASHBOARD_LATEST_FILENAME",
    "FORECAST_SOURCE_ESIOS",
    "FORECAST_SOURCE_OWN",
    "FORECAST_SOURCE_RESIDUAL",
    "NOTEBOOK_KEY",
    "TARGET_FORECAST_SERIES",
    "adapt_feature_frame_for_strategy",
    "apply_autoregressive_residual_correction",
    "apply_physical_prediction_constraints",
    "append_derived_prediction_rows",
    "build_daily_prediction_summary_rows",
    "build_forecast_lookup",
    "build_historical_residual_lookup",
    "build_own_model_prediction_rows",
    "build_operational_prediction_rows",
    "extract_weather_rows_for_target",
    "fetch_live_energy_history_rows",
    "fetch_live_official_forecast_rows",
    "fetch_live_weather_feature_rows",
    "generate_operational_prediction",
    "load_operational_model_manifest",
    "load_latest_prediction_payload",
    "normalize_open_meteo_time",
    "target_window_for_api",
]
