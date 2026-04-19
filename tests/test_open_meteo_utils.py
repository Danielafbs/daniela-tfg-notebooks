from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "notebooks"))

import utils  # noqa: E402


class FetchOpenMeteoRunPayloadTests(unittest.TestCase):
    @patch("utils.request_json")
    def test_fetch_open_meteo_run_payload_uses_single_runs_when_available(self, request_json_mock):
        request_json_mock.return_value = {"hourly": {"time": ["2026-04-06T00:00"]}}

        payload = utils.fetch_open_meteo_run_payload(
            latitude=40.4,
            longitude=-3.7,
            run="2026-04-06T00:00:00Z",
            forecast_days=2,
        )

        self.assertEqual(payload["requested_run"], "2026-04-06T00:00")
        self.assertEqual(payload["source_endpoint"], "single-runs-api")
        self.assertFalse(payload["fallback_used"])
        self.assertEqual(request_json_mock.call_count, 1)
        self.assertEqual(
            request_json_mock.call_args.kwargs["params"]["run"],
            "2026-04-06T00:00",
        )

    @patch("utils.request_json")
    def test_fetch_open_meteo_run_payload_falls_back_to_historical_forecast(self, request_json_mock):
        request_json_mock.side_effect = [
            HTTPError(
                "https://single-runs-api.open-meteo.com/v1/forecast",
                500,
                "Internal Server Error",
                hdrs=None,
                fp=None,
            ),
            {"hourly": {"time": ["2026-01-06T00:00", "2026-01-07T23:00"]}},
        ]

        payload = utils.fetch_open_meteo_run_payload(
            latitude=40.4,
            longitude=-3.7,
            run="2026-01-06T00:00",
            forecast_days=2,
        )

        self.assertEqual(payload["requested_run"], "2026-01-06T00:00")
        self.assertEqual(payload["source_endpoint"], "historical-forecast-api")
        self.assertTrue(payload["fallback_used"])
        self.assertEqual(
            payload["fallback_reason"],
            "HTTPError: HTTP Error 500: Internal Server Error",
        )
        self.assertEqual(request_json_mock.call_count, 2)
        self.assertEqual(
            request_json_mock.call_args_list[1].args[0],
            "https://historical-forecast-api.open-meteo.com/v1/forecast",
        )
        self.assertEqual(
            request_json_mock.call_args_list[1].kwargs["params"]["start_date"],
            "2026-01-06",
        )
        self.assertEqual(
            request_json_mock.call_args_list[1].kwargs["params"]["end_date"],
            "2026-01-07",
        )


class RequestJsonTests(unittest.TestCase):
    @patch("utils.request_bytes")
    def test_request_json_retries_when_payload_is_empty(self, request_bytes_mock):
        request_bytes_mock.side_effect = [
            b"",
            json.dumps({"ok": True}).encode("utf-8"),
        ]

        payload = utils.request_json("https://example.test/api", retries=2)

        self.assertEqual(payload, {"ok": True})
        self.assertEqual(request_bytes_mock.call_count, 2)


class TimezoneFallbackTests(unittest.TestCase):
    @patch("utils.ZoneInfo", side_effect=utils.ZoneInfoNotFoundError("missing tzdata"))
    def test_to_timezone_iso_falls_back_for_europe_madrid(self, zoneinfo_mock):
        localized = utils.to_timezone_iso(
            "2026-07-01T12:00:00+00:00",
            "Europe/Madrid",
        )

        self.assertEqual(localized, "2026-07-01T14:00:00+02:00")
        self.assertGreaterEqual(zoneinfo_mock.call_count, 1)

    @patch("utils.ZoneInfo", side_effect=utils.ZoneInfoNotFoundError("missing tzdata"))
    def test_infer_esios_issue_time_uses_fallback_timezone_rules(self, zoneinfo_mock):
        issue_time = utils.infer_esios_issue_time_utc(
            "2026-04-01T22:00:00+00:00",
            "forecast_oficial",
            timezone_name="Europe/Madrid",
        )

        self.assertEqual(issue_time, "2026-04-01T10:00:00+00:00")
        self.assertGreaterEqual(zoneinfo_mock.call_count, 2)


class SettingsTests(unittest.TestCase):
    @patch("utils.load_env_file")
    def test_load_settings_defaults_to_12_open_meteo_points(self, load_env_file_mock):
        load_env_file_mock.return_value = {}
        with patch.dict(os.environ, {}, clear=True):
            settings = utils.load_settings()

        self.assertEqual(len(settings.open_meteo_points), 12)
        self.assertEqual(
            settings.open_meteo_points,
            (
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
            ),
        )

    @patch("utils.load_env_file")
    def test_build_source_overview_rows_mentions_doce_puntos(self, load_env_file_mock):
        load_env_file_mock.return_value = {}
        with patch.dict(os.environ, {}, clear=True):
            settings = utils.load_settings()

        rows = utils.build_source_overview_rows(settings)
        weather_row = next(row for row in rows if row["Fuente"] == "Open-Meteo single-runs")
        self.assertIn("Doce puntos peninsulares", weather_row["Notas"])


class WeatherPointOffsetsTests(unittest.TestCase):
    def test_weather_point_offsets_supports_all_default_points(self):
        offsets = [utils.weather_point_offsets(point) for point in utils.DEFAULT_OPEN_METEO_POINTS]

        self.assertEqual(len(offsets), 12)
        self.assertTrue(all(set(item.keys()) == {"temperature", "dew_point", "wind", "pressure", "cloud"} for item in offsets))

    def test_weather_point_offsets_generate_spatial_variation(self):
        coruna = utils.weather_point_offsets("43.36,-8.41")
        almeria = utils.weather_point_offsets("36.84,-2.46")

        self.assertNotEqual(coruna, almeria)
        self.assertLess(coruna["temperature"], almeria["temperature"])


class CosineLatitudeWeightsTests(unittest.TestCase):
    def test_cosine_latitude_weights_preserve_point_labels(self):
        points = ("43.36,-8.41", "40.42,-3.70")

        rows = utils.cosine_latitude_weights(points)

        self.assertEqual([row["Punto"] for row in rows], list(points))


class EsiosExtractionTests(unittest.TestCase):
    @patch("utils.request_json")
    def test_fetch_esios_indicator_payload_chunks_and_merges_values(self, request_json_mock):
        settings = utils.ProjectSettings(
            esios_api_key="test-key",
            omie_base_url="https://www.omie.es/es",
            open_meteo_points=utils.DEFAULT_OPEN_METEO_POINTS,
            peninsular_timezone="Europe/Madrid",
            training_start="2026-01-01",
            training_end="2026-01-31",
            db_path=Path("data/tfg.db"),
        )
        request_json_mock.side_effect = [
            {
                "indicator": {
                    "id": 1295,
                    "values_updated_at": "2026-01-15T08:00:00Z",
                    "values": [
                        {"value": 2.0, "datetime_utc": "2026-01-11T00:00:00Z"},
                        {"value": 1.0, "datetime_utc": "2026-01-01T00:00:00Z"},
                    ],
                }
            },
            {
                "indicator": {
                    "id": 1295,
                    "values_updated_at": "2026-01-25T09:00:00Z",
                    "values": [
                        {"value": 3.0, "datetime_utc": "2026-01-21T00:00:00Z"},
                        {"value": 3.0, "datetime_utc": "2026-01-21T00:00:00Z"},
                    ],
                }
            },
        ]

        payload = utils.fetch_esios_indicator_payload(
            1295,
            start_date="2026-01-01",
            end_date="2026-01-25",
            settings=settings,
            chunk_days=20,
        )

        self.assertEqual(request_json_mock.call_count, 2)
        self.assertEqual(
            request_json_mock.call_args_list[0].kwargs["params"],
            {"start_date": "2026-01-01", "end_date": "2026-01-20"},
        )
        self.assertEqual(
            request_json_mock.call_args_list[1].kwargs["params"],
            {"start_date": "2026-01-20", "end_date": "2026-01-25"},
        )
        self.assertEqual(
            [row["datetime_utc"] for row in payload["indicator"]["values"]],
            [
                "2026-01-01T00:00:00Z",
                "2026-01-11T00:00:00Z",
                "2026-01-21T00:00:00Z",
            ],
        )
        self.assertEqual(payload["indicator"]["values_updated_at"], "2026-01-25T09:00:00Z")
        self.assertEqual(
            payload["requested_windows"],
            [
                {"start_date": "2026-01-01", "end_date": "2026-01-20"},
                {"start_date": "2026-01-20", "end_date": "2026-01-25"},
            ],
        )
        self.assertEqual(payload["chunk_overlap_days"], 1)

    def test_extract_esios_raw_rows_maps_payload_and_infers_issue_time(self):
        payload = {
            "indicator": {
                "magnitud": [{"name": "Potencia"}],
                "values": [
                    {
                        "value": 123.4,
                        "datetime": "2026-04-02T00:00:00.000+02:00",
                        "datetime_utc": "2026-04-01T22:00:00Z",
                    }
                ]
            }
        }

        rows = utils.extract_esios_raw_rows(
            payload,
            logical_name="solar_pv_forecast",
        )

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["Serie"], "solar_pv_forecast")
        self.assertEqual(rows[0]["Target"], "solar")
        self.assertEqual(rows[0]["Familia"], "forecast_oficial")
        self.assertEqual(rows[0]["raw_timestamp"], "2026-04-01T22:00:00+00:00")
        self.assertEqual(rows[0]["issue_time"], "2026-04-01T10:00:00+00:00")
        self.assertEqual(rows[0]["source_magnitude"], "Potencia")
        self.assertEqual(rows[0]["source_resolution_minutes"], "15")
        self.assertEqual(rows[0]["hourly_conversion_rule"], "mean_quarter_hour_power_samples")
        self.assertEqual(rows[0]["comparable_unit"], "MW")

    def test_extract_esios_raw_rows_preserves_energy_semantics_for_p48(self):
        payload = {
            "indicator": {
                "magnitud": [{"name": "Energía"}],
                "values": [
                    {
                        "value": 12.5,
                        "datetime_utc": "2026-04-01T22:15:00Z",
                    }
                ],
            }
        }

        rows = utils.extract_esios_raw_rows(
            payload,
            logical_name="wind_p48",
        )

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["Familia"], "p48")
        self.assertEqual(rows[0]["source_magnitude"], "Energia")
        self.assertEqual(rows[0]["source_resolution_minutes"], "15")
        self.assertEqual(
            rows[0]["hourly_conversion_rule"],
            "sum_quarter_hour_energy_to_hourly_average_power_equivalent",
        )
        self.assertEqual(rows[0]["comparable_unit"], "MW")


class OpenMeteoExtractionTests(unittest.TestCase):
    @patch("utils.request_json")
    def test_fetch_open_meteo_historical_payload_chunks_and_merges_hours(self, request_json_mock):
        request_json_mock.side_effect = [
            {
                "latitude": 40.42,
                "longitude": -3.70,
                "hourly_units": {"time": "iso8601", "temperature_2m": "°C"},
                "hourly": {
                    "time": ["2026-04-01T00:00", "2026-04-01T01:00"],
                    "temperature_2m": [10.0, 11.0],
                },
            },
            {
                "latitude": 40.42,
                "longitude": -3.70,
                "hourly_units": {"time": "iso8601", "temperature_2m": "°C"},
                "hourly": {
                    "time": ["2026-04-01T01:00", "2026-04-01T02:00"],
                    "temperature_2m": [11.0, 12.0],
                },
            },
        ]

        payload = utils.fetch_open_meteo_historical_payload(
            latitude=40.42,
            longitude=-3.70,
            start_date="2026-04-01",
            end_date="2026-04-10",
            chunk_days=5,
        )

        self.assertEqual(request_json_mock.call_count, 2)
        self.assertEqual(
            request_json_mock.call_args_list[0].kwargs["params"]["start_date"],
            "2026-04-01",
        )
        self.assertEqual(
            request_json_mock.call_args_list[0].kwargs["params"]["end_date"],
            "2026-04-05",
        )
        self.assertEqual(
            request_json_mock.call_args_list[1].kwargs["params"]["start_date"],
            "2026-04-06",
        )
        self.assertEqual(
            request_json_mock.call_args_list[1].kwargs["params"]["end_date"],
            "2026-04-10",
        )
        self.assertEqual(
            payload["hourly"]["time"],
            ["2026-04-01T00:00", "2026-04-01T01:00", "2026-04-01T02:00"],
        )
        self.assertEqual(payload["hourly"]["temperature_2m"], [10.0, 11.0, 12.0])
        self.assertEqual(
            payload["requested_windows"],
            [
                {"start_date": "2026-04-01", "end_date": "2026-04-05"},
                {"start_date": "2026-04-06", "end_date": "2026-04-10"},
            ],
        )

    def test_extract_open_meteo_raw_rows_keeps_requested_utc_day(self):
        payload = {
            "hourly": {
                "time": [
                    "2026-04-01T00:00",
                    "2026-04-01T01:00",
                    "2026-04-02T00:00",
                ],
                "temperature_2m": [10.0, 11.0, 12.0],
                "dew_point_2m": [4.0, 5.0, 6.0],
                "wind_speed_10m": [2.0, 2.5, 3.0],
                "wind_speed_100m": [5.0, 5.5, 6.0],
                "wind_direction_10m": [180, 190, 200],
                "wind_direction_100m": [190, 200, 210],
                "precipitation": [0.0, 0.1, 0.0],
                "surface_pressure": [1015.0, 1014.5, 1014.0],
                "cloud_cover": [20.0, 25.0, 30.0],
                "shortwave_radiation": [0.0, 12.0, 0.0],
            }
        }

        rows, dropped = utils.extract_open_meteo_raw_rows(
            payload,
            point_label="40.42,-3.70",
            requested_run_utc="2026-04-01T00:00:00+00:00",
            keep_date_utc="2026-04-01",
        )

        self.assertEqual(dropped, 0)
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(row["valid_time"].startswith("2026-04-01") for row in rows))
        self.assertEqual(rows[0]["run_time"], "2026-04-01T00:00:00+00:00")

    def test_extract_open_meteo_historical_rows_assigns_daily_operational_run(self):
        payload = {
            "hourly": {
                "time": ["2026-04-01T00:00", "2026-04-01T01:00"],
                "temperature_2m": [10.0, 11.0],
                "dew_point_2m": [4.0, 5.0],
                "wind_speed_10m": [2.0, 2.5],
                "wind_speed_100m": [5.0, 5.5],
                "wind_direction_10m": [180, 190],
                "wind_direction_100m": [190, 200],
                "precipitation": [0.0, 0.1],
                "surface_pressure": [1015.0, 1014.5],
                "cloud_cover": [20.0, 25.0],
                "shortwave_radiation": [0.0, 12.0],
            }
        }

        rows, dropped = utils.extract_open_meteo_historical_rows(
            payload,
            point_label="40.42,-3.70",
            weather_run_hour="00:00",
        )

        self.assertEqual(dropped, 0)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["run_time"], "2026-04-01T00:00:00+00:00")
        self.assertEqual(rows[1]["run_time"], "2026-04-01T00:00:00+00:00")


class WeatherStandardizationTests(unittest.TestCase):
    def test_standardize_weather_rows_reweights_when_a_point_is_missing(self):
        settings = utils.ProjectSettings(
            esios_api_key="",
            omie_base_url="https://www.omie.es/es",
            open_meteo_points=("43.36,-8.41", "40.42,-3.70"),
            peninsular_timezone="Europe/Madrid",
            training_start="2026-04-01",
            training_end="2026-04-02",
            db_path=Path("data/tfg.db"),
        )
        rows = [
            {
                "Punto": "43.36,-8.41",
                "run_time": "2026-04-01T00:00:00+00:00",
                "valid_time": "2026-04-01T00:00:00+00:00",
                "temperature_2m": 10.0,
                "dew_point_2m": 5.0,
                "wind_speed_10m": 2.0,
                "wind_speed_100m": 4.0,
                "wind_direction_10m": 180.0,
                "wind_direction_100m": 190.0,
                "precipitation": 0.0,
                "surface_pressure": 1015.0,
                "cloud_cover": 20.0,
                "shortwave_radiation": 0.0,
            }
        ]

        point_rows, peninsular_rows, quality_rows = utils.standardize_weather_rows(rows, settings)

        self.assertEqual(len(point_rows), 1)
        self.assertEqual(len(peninsular_rows), 1)
        self.assertEqual(peninsular_rows[0]["temperature_2m"], 10.0)
        self.assertEqual(peninsular_rows[0]["n_points"], 1)
        self.assertEqual(
            next(row for row in quality_rows if row["Indicador"] == "filas agregadas peninsulares")["Valor"],
            "1",
        )


class EnergyStandardizationTests(unittest.TestCase):
    def test_standardize_energy_rows_imputes_zero_for_safe_solar_p48_night_partial(self):
        settings = utils.ProjectSettings(
            esios_api_key="",
            omie_base_url="https://www.omie.es/es",
            open_meteo_points=utils.DEFAULT_OPEN_METEO_POINTS,
            peninsular_timezone="Europe/Madrid",
            training_start="2026-01-01",
            training_end="2026-01-02",
            db_path=Path("data/tfg.db"),
        )
        rows = [
            {
                "Serie": "solar_pv_p48",
                "Target": "solar",
                "Familia": "p48",
                "source_magnitude": "Energia",
                "source_resolution_minutes": 15,
                "hourly_conversion_rule": "sum_quarter_hour_energy_to_hourly_average_power_equivalent",
                "comparable_unit": "MW",
                "raw_timestamp": "2025-12-05T04:00:00+00:00",
                "issue_time": "2025-12-04T19:00:00+00:00",
                "value": 0.025,
            },
            {
                "Serie": "solar_pv_p48",
                "Target": "solar",
                "Familia": "p48",
                "source_magnitude": "Energia",
                "source_resolution_minutes": 15,
                "hourly_conversion_rule": "sum_quarter_hour_energy_to_hourly_average_power_equivalent",
                "comparable_unit": "MW",
                "raw_timestamp": "2025-12-05T04:15:00+00:00",
                "issue_time": "2025-12-04T19:00:00+00:00",
                "value": 16.95,
            },
        ]

        clean_rows, quality_rows = utils.standardize_energy_rows(rows, settings)

        self.assertEqual(len(clean_rows), 1)
        self.assertEqual(clean_rows[0]["value_mw"], 0.0)
        self.assertEqual(
            clean_rows[0]["aggregation_rule"],
            "imputacion_cero_nocturno_solar_p48",
        )
        self.assertEqual(
            next(
                row
                for row in quality_rows
                if row["Indicador"] == "filas solar_p48 imputadas a cero por parcial nocturno"
            )["Valor"],
            "1",
        )

    def test_standardize_energy_rows_rescales_p48_energy_to_hourly_comparable_mw(self):
        settings = utils.ProjectSettings(
            esios_api_key="",
            omie_base_url="https://www.omie.es/es",
            open_meteo_points=utils.DEFAULT_OPEN_METEO_POINTS,
            peninsular_timezone="Europe/Madrid",
            training_start="2026-01-01",
            training_end="2026-01-02",
            db_path=Path("data/tfg.db"),
        )
        rows = [
            {
                "Serie": "wind_p48",
                "Target": "eolica",
                "Familia": "p48",
                "source_magnitude": "Energia",
                "source_resolution_minutes": 15,
                "hourly_conversion_rule": "sum_quarter_hour_energy_to_hourly_average_power_equivalent",
                "comparable_unit": "MW",
                "raw_timestamp": "2026-01-01T10:00:00+00:00",
                "issue_time": "2025-12-31T19:00:00+00:00",
                "value": 100.0,
            },
            {
                "Serie": "wind_p48",
                "Target": "eolica",
                "Familia": "p48",
                "source_magnitude": "Energia",
                "source_resolution_minutes": 15,
                "hourly_conversion_rule": "sum_quarter_hour_energy_to_hourly_average_power_equivalent",
                "comparable_unit": "MW",
                "raw_timestamp": "2026-01-01T10:15:00+00:00",
                "issue_time": "2025-12-31T19:00:00+00:00",
                "value": 110.0,
            },
            {
                "Serie": "wind_p48",
                "Target": "eolica",
                "Familia": "p48",
                "source_magnitude": "Energia",
                "source_resolution_minutes": 15,
                "hourly_conversion_rule": "sum_quarter_hour_energy_to_hourly_average_power_equivalent",
                "comparable_unit": "MW",
                "raw_timestamp": "2026-01-01T10:30:00+00:00",
                "issue_time": "2025-12-31T19:00:00+00:00",
                "value": 120.0,
            },
            {
                "Serie": "wind_p48",
                "Target": "eolica",
                "Familia": "p48",
                "source_magnitude": "Energia",
                "source_resolution_minutes": 15,
                "hourly_conversion_rule": "sum_quarter_hour_energy_to_hourly_average_power_equivalent",
                "comparable_unit": "MW",
                "raw_timestamp": "2026-01-01T10:45:00+00:00",
                "issue_time": "2025-12-31T19:00:00+00:00",
                "value": 130.0,
            },
        ]

        clean_rows, _ = utils.standardize_energy_rows(rows, settings)

        self.assertEqual(len(clean_rows), 1)
        self.assertEqual(clean_rows[0]["value_mw"], 460.0)
        self.assertEqual(clean_rows[0]["aggregation_rule"], "suma_horaria_equivalente")
        self.assertEqual(clean_rows[0]["source_magnitude"], "Energia")
        self.assertEqual(clean_rows[0]["source_resolution_minutes"], 15)
        self.assertEqual(
            clean_rows[0]["hourly_conversion_rule"],
            "sum_quarter_hour_energy_to_hourly_average_power_equivalent",
        )
        self.assertEqual(clean_rows[0]["comparable_unit"], "MW")

    def test_standardize_energy_rows_keeps_power_series_as_hourly_mean(self):
        settings = utils.ProjectSettings(
            esios_api_key="",
            omie_base_url="https://www.omie.es/es",
            open_meteo_points=utils.DEFAULT_OPEN_METEO_POINTS,
            peninsular_timezone="Europe/Madrid",
            training_start="2026-01-01",
            training_end="2026-01-02",
            db_path=Path("data/tfg.db"),
        )
        rows = [
            {
                "Serie": "demand_forecast",
                "Target": "demanda",
                "Familia": "forecast_oficial",
                "source_magnitude": "Potencia",
                "source_resolution_minutes": 15,
                "hourly_conversion_rule": "mean_quarter_hour_power_samples",
                "comparable_unit": "MW",
                "raw_timestamp": "2026-01-01T10:00:00+00:00",
                "issue_time": "2025-12-31T11:00:00+00:00",
                "value": 10.0,
            },
            {
                "Serie": "demand_forecast",
                "Target": "demanda",
                "Familia": "forecast_oficial",
                "source_magnitude": "Potencia",
                "source_resolution_minutes": 15,
                "hourly_conversion_rule": "mean_quarter_hour_power_samples",
                "comparable_unit": "MW",
                "raw_timestamp": "2026-01-01T10:15:00+00:00",
                "issue_time": "2025-12-31T11:00:00+00:00",
                "value": 14.0,
            },
            {
                "Serie": "demand_forecast",
                "Target": "demanda",
                "Familia": "forecast_oficial",
                "source_magnitude": "Potencia",
                "source_resolution_minutes": 15,
                "hourly_conversion_rule": "mean_quarter_hour_power_samples",
                "comparable_unit": "MW",
                "raw_timestamp": "2026-01-01T10:30:00+00:00",
                "issue_time": "2025-12-31T11:00:00+00:00",
                "value": 18.0,
            },
            {
                "Serie": "demand_forecast",
                "Target": "demanda",
                "Familia": "forecast_oficial",
                "source_magnitude": "Potencia",
                "source_resolution_minutes": 15,
                "hourly_conversion_rule": "mean_quarter_hour_power_samples",
                "comparable_unit": "MW",
                "raw_timestamp": "2026-01-01T10:45:00+00:00",
                "issue_time": "2025-12-31T11:00:00+00:00",
                "value": 22.0,
            },
        ]

        clean_rows, _ = utils.standardize_energy_rows(rows, settings)

        self.assertEqual(len(clean_rows), 1)
        self.assertEqual(clean_rows[0]["value_mw"], 16.0)
        self.assertEqual(clean_rows[0]["aggregation_rule"], "media_horaria")


class ValidationRowsTests(unittest.TestCase):
    def test_build_ingestion_validation_rows_separates_night_imputation_from_hard_failures(self):
        energy_rows = [
            {
                "Serie": "solar_pv_p48",
                "Target": "solar",
                "Familia": "p48",
                "source_magnitude": "Energia",
                "source_resolution_minutes": 15,
                "hourly_conversion_rule": "sum_quarter_hour_energy_to_hourly_average_power_equivalent",
                "comparable_unit": "MW",
                "valid_time_utc": "2026-05-01T21:00:00+00:00",
                "valid_time_peninsular": "2026-05-01T23:00:00+02:00",
                "issue_time_utc": "2026-05-01T18:00:00+00:00",
                "resolution_minutes": 60,
                "aggregation_rule": "media_horaria",
                "value_mw": 0.0,
                "n_raw_rows": 4,
            },
            {
                "Serie": "solar_pv_p48",
                "Target": "solar",
                "Familia": "p48",
                "source_magnitude": "Energia",
                "source_resolution_minutes": 15,
                "hourly_conversion_rule": "sum_quarter_hour_energy_to_hourly_average_power_equivalent",
                "comparable_unit": "MW",
                "valid_time_utc": "2026-05-01T22:00:00+00:00",
                "valid_time_peninsular": "2026-05-02T00:00:00+02:00",
                "issue_time_utc": "2026-05-01T18:00:00+00:00",
                "resolution_minutes": 60,
                "aggregation_rule": "imputacion_cero_nocturno_solar_p48",
                "value_mw": 0.0,
                "n_raw_rows": 1,
            },
            {
                "Serie": "solar_pv_p48",
                "Target": "solar",
                "Familia": "p48",
                "source_magnitude": "Energia",
                "source_resolution_minutes": 15,
                "hourly_conversion_rule": "sum_quarter_hour_energy_to_hourly_average_power_equivalent",
                "comparable_unit": "MW",
                "valid_time_utc": "2026-05-02T05:00:00+00:00",
                "valid_time_peninsular": "2026-05-02T07:00:00+02:00",
                "issue_time_utc": "2026-05-01T18:00:00+00:00",
                "resolution_minutes": 60,
                "aggregation_rule": "media_horaria",
                "value_mw": 14.39,
                "n_raw_rows": 2,
            },
            {
                "Serie": "solar_pv_p48",
                "Target": "solar",
                "Familia": "p48",
                "source_magnitude": "Energia",
                "source_resolution_minutes": 15,
                "hourly_conversion_rule": "sum_quarter_hour_energy_to_hourly_average_power_equivalent",
                "comparable_unit": "MW",
                "valid_time_utc": "2026-05-02T06:00:00+00:00",
                "valid_time_peninsular": "2026-05-02T08:00:00+02:00",
                "issue_time_utc": "2026-05-01T18:00:00+00:00",
                "resolution_minutes": 60,
                "aggregation_rule": "media_horaria",
                "value_mw": 18.0,
                "n_raw_rows": 4,
            },
            {
                "Serie": "wind_p48",
                "Target": "eolica",
                "Familia": "p48",
                "source_magnitude": "Energia",
                "source_resolution_minutes": 15,
                "hourly_conversion_rule": "sum_quarter_hour_energy_to_hourly_average_power_equivalent",
                "comparable_unit": "MW",
                "valid_time_utc": "2026-05-02T06:00:00+00:00",
                "valid_time_peninsular": "2026-05-02T08:00:00+02:00",
                "issue_time_utc": "2026-05-01T18:00:00+00:00",
                "resolution_minutes": 60,
                "aggregation_rule": "media_horaria",
                "value_mw": 10.0,
                "n_raw_rows": 4,
            },
        ]
        weather_point_rows = [
            {
                "Punto": "40.42,-3.70",
                "run_time_utc": "2026-05-01T00:00:00+00:00",
                "valid_time_utc": "2026-05-01T22:00:00+00:00",
                "valid_time_peninsular": "2026-05-02T00:00:00+02:00",
                "temperature_2m": 10.0,
                "dew_point_2m": 5.0,
                "wind_speed_10m": 2.0,
                "wind_speed_100m": 4.0,
                "wind_direction_10m": 180.0,
                "wind_direction_100m": 190.0,
                "precipitation": 0.0,
                "surface_pressure": 1015.0,
                "cloud_cover": 20.0,
                "shortwave_radiation": 0.0,
                "relative_humidity": 60.0,
            }
        ]
        weather_peninsular_rows = [
            {
                "run_time_utc": "2026-05-01T00:00:00+00:00",
                "valid_time_utc": "2026-05-01T22:00:00+00:00",
                "valid_time_peninsular": "2026-05-02T00:00:00+02:00",
                "aggregation_rule": "media_ponderada_coseno_latitud",
                "n_points": 1,
                "temperature_2m": 10.0,
                "dew_point_2m": 5.0,
                "wind_speed_10m": 2.0,
                "wind_speed_100m": 4.0,
                "precipitation": 0.0,
                "surface_pressure": 1015.0,
                "cloud_cover": 20.0,
                "shortwave_radiation": 0.0,
                "relative_humidity": 60.0,
            }
        ]

        rows = utils.build_ingestion_validation_rows(
            energy_rows,
            weather_point_rows,
            weather_peninsular_rows,
            expected_points=1,
        )
        index = {row["Indicador"]: row["Valor"] for row in rows}

        self.assertEqual(index["filas energia con n_raw_rows inesperado"], "1")
        self.assertEqual(index["filas energia con magnitud fuente inesperada"], "0")
        self.assertEqual(index["filas energia con resolucion fuente inesperada"], "0")
        self.assertEqual(
            index["filas energia solar_p48 imputadas a cero por parcial nocturno"],
            "1",
        )
        self.assertEqual(index["filas energia parciales toleradas por borde de ventana"], "0")
        self.assertEqual(index["filas energia con n_raw_rows inesperado bruto"], "2")


if __name__ == "__main__":
    unittest.main()
