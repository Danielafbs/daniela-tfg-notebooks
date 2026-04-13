from __future__ import annotations

import html
import json
import math
import os
import sqlite3
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence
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
        "40.4,-3.7;41.5,-4.5;39.6,-0.6",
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


def cosine_latitude_weights(points: Sequence[str]) -> list[dict[str, str | float]]:
    raw_weights: list[float] = []
    parsed_points: list[tuple[float, float]] = []
    for point in points:
        lat, lon = parse_point_label(point)
        parsed_points.append((lat, lon))
        raw_weights.append(math.cos(math.radians(lat)))

    total = sum(raw_weights)
    normalized = [weight / total for weight in raw_weights]
    rows: list[dict[str, str | float]] = []
    for (lat, lon), weight in zip(parsed_points, normalized, strict=True):
        rows.append(
            {
                "Punto": f"{lat:.1f},{lon:.1f}",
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
            "Notas": "Tres puntos peninsulares con sintesis espacial por coseno de latitud.",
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
    "display_table",
    "ensure_runtime_dirs",
    "initialize_database",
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
    "peninsular_calendar_features",
    "project_root",
    "project_summary_payload",
    "records_shape",
    "save_notebook_artifact",
    "season_from_month",
    "to_timezone_iso",
    "to_utc_iso",
]
