from __future__ import annotations

import html
import json
import math
import os
import re
import sqlite3
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence
from urllib.error import HTTPError, URLError
from zoneinfo import ZoneInfo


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
        training_start=os.getenv("TRAINING_START", "2021-01-01"),
        training_end=os.getenv("TRAINING_END", "2026-04-06"),
        db_path=db_path,
    )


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


def iter_date_range(start_date: date, end_date: date) -> list[date]:
    if start_date > end_date:
        raise ValueError("start_date no puede ser posterior a end_date.")
    total_days = (end_date - start_date).days
    return [start_date + timedelta(days=offset) for offset in range(total_days + 1)]


def date_windows(start_date: date, end_date: date, *, chunk_days: int = 90) -> list[tuple[date, date]]:
    if chunk_days <= 0:
        raise ValueError("chunk_days debe ser positivo.")
    windows: list[tuple[date, date]] = []
    current = start_date
    while current <= end_date:
        chunk_end = min(current + timedelta(days=chunk_days - 1), end_date)
        windows.append((current, chunk_end))
        current = chunk_end + timedelta(days=1)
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
    {"Indicador": "84", "Serie": "solar_pv_p48", "Tipo": "programa P48"},
    {"Indicador": "551", "Serie": "wind_real_peninsular", "Tipo": "real"},
    {"Indicador": "541", "Serie": "wind_forecast", "Tipo": "forecast oficial ex-ante"},
    {"Indicador": "10010", "Serie": "wind_p48", "Tipo": "programa P48"},
    {"Indicador": "1293", "Serie": "demand_real_peninsular", "Tipo": "real"},
    {"Indicador": "460", "Serie": "demand_forecast", "Tipo": "forecast oficial ex-ante"},
    {"Indicador": "10027", "Serie": "demand_p48", "Tipo": "programa P48"},
)

OPEN_METEO_HOURLY_VARIABLES: tuple[str, ...] = (
    "temperature_2m",
    "dew_point_2m",
    "wind_speed_10m",
    "wind_speed_100m",
    "wind_direction_10m",
    "wind_direction_100m",
    "precipitation",
    "surface_pressure",
    "cloud_cover",
    "shortwave_radiation",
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
            "Notas": "Solar, eolica y demanda peninsular; real, forecast oficial y P48.",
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
            "Fuente": "ESIOS forecast y P48",
            "Resolucion": "15 min",
            "Contrato temporal": "Benchmarks ex-ante oficiales por target.",
            "Riesgo controlado": "Se comparan como baseline, no como verdad observada.",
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
        {"Familia": "Baselines", "Contenido": "Persistencia diaria, semanal, forecast oficial y P48."},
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


def to_timezone_iso(value: str | datetime, timezone_name: str) -> str:
    parsed = parse_iso_datetime(value) if isinstance(value, str) else value
    if parsed.tzinfo is None:
        raise ValueError("Datetime sin timezone explicita.")
    return parsed.astimezone(ZoneInfo(timezone_name)).isoformat()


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
    parsed = parse_iso_datetime(value) if isinstance(value, str) else value
    if parsed.tzinfo is None:
        raise ValueError("Datetime sin timezone explicita.")
    localized = parsed.astimezone(ZoneInfo(timezone_name))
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
) -> dict[str, Any]:
    resolved = settings or load_settings()
    if not resolved.esios_api_key:
        raise ValueError("ESIOS_API_KEY es obligatorio para descargar desde ESIOS.")
    return request_json(
        f"https://api.esios.ree.es/indicators/{indicator_id}",
        params={"start_date": start_date, "end_date": end_date},
        headers={
            "Accept": "application/json; application/vnd.esios-api-v2+json",
            "Content-Type": "application/json",
            "x-api-key": resolved.esios_api_key,
            "User-Agent": "daniela-tfg-notebooks/0.1.0",
        },
        timeout_s=120.0,
    )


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


def fetch_open_meteo_historical_payload(
    *,
    latitude: float,
    longitude: float,
    start_date: str,
    end_date: str,
) -> dict[str, Any]:
    payload = request_json(
        "https://historical-forecast-api.open-meteo.com/v1/forecast",
        params={
            "latitude": latitude,
            "longitude": longitude,
            "start_date": start_date,
            "end_date": end_date,
            "hourly": ",".join(OPEN_METEO_HOURLY_VARIABLES),
            "timezone": "UTC",
        },
        timeout_s=60.0,
        retries=2,
    )
    payload["requested_start_date"] = start_date
    payload["requested_end_date"] = end_date
    payload["source_endpoint"] = "historical-forecast-api"
    payload["fallback_used"] = False
    payload["fallback_reason"] = None
    payload["issue_time_semantics"] = "continuous_historical_forecast"
    return payload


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


def load_predictions_bundle(*_: Any, **__: Any) -> Any:
    raise NotImplementedError(
        "Las predicciones persistidas por familia se implementaran a partir de 06_baselines.ipynb."
    )


__all__ = [
    "ESIOS_SERIES",
    "MONTH_NAMES_ES",
    "NOTEBOOK_SEQUENCE",
    "OPEN_METEO_HOURLY_VARIABLES",
    "ProjectSettings",
    "WEEKDAY_NAMES_ES",
    "build_footer_markdown",
    "build_joint_hourly_dataset",
    "build_modeling_family_rows",
    "build_temporal_contract_rows",
    "build_weather_feature_rows",
    "build_derived_analytics_rows",
    "build_open_meteo_rows",
    "build_records_profile_rows",
    "build_scope_limit_rows",
    "build_source_overview_rows",
    "build_strategy_rows",
    "checkpoint_exists",
    "cosine_latitude_weights",
    "derive_relative_humidity",
    "download_recent_api_smoke",
    "display_table",
    "ensure_runtime_dirs",
    "fetch_esios_indicator_payload",
    "fetch_open_meteo_historical_payload",
    "fetch_open_meteo_run_payload",
    "fetch_omie_file",
    "initialize_database",
    "iter_date_range",
    "load_env_file",
    "load_notebook_artifact",
    "load_predictions_bundle",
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
    "load_residual_price_bundle",
    "load_conclusions_summary",
    "open_sqlite_connection",
    "parse_iso_datetime",
    "parse_iso_date",
    "peninsular_calendar_features",
    "project_root",
    "project_summary_payload",
    "request_bytes",
    "request_json",
    "records_shape",
    "save_notebook_artifact",
    "season_from_month",
    "subtract_calendar_months",
    "to_timezone_iso",
    "to_utc_iso",
    "weather_point_offsets",
]
