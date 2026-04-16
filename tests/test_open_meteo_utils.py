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


if __name__ == "__main__":
    unittest.main()
