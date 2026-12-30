import io
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit
from urllib.error import HTTPError, URLError

from fastapi.testclient import TestClient

from backend.main import create_app
from backend.services.weather_forecast import tomorrow_forecast


class WeatherForecastTests(unittest.TestCase):
    @patch('backend.services.weather_forecast.urlopen')
    def test_picks_tomorrow_in_korea_even_across_utc_year_boundary(self, upstream):
        upstream.return_value = io.StringIO(json.dumps({'daily': {
            'time': ['2026-12-31', '2027-01-01'], 'weather_code': [0, 71],
            'temperature_2m_min': [0, -2], 'temperature_2m_max': [5, 2],
            'precipitation_probability_max': [0, 70], 'precipitation_sum': [0, 2.5],
        }}))
        with patch.dict('os.environ', {'BAKERY_STORE_REGION': '부산',
                                      'BAKERY_STORE_LATITUDE': '35.18', 'BAKERY_STORE_LONGITUDE': '129.07'}):
            result = tomorrow_forecast(datetime(2026, 12, 30, 16, tzinfo=timezone.utc))
        self.assertEqual(result['date'], '2027-01-01')
        self.assertEqual(result['region'], '부산')
        self.assertEqual(result['condition'], '눈')
        self.assertEqual(result['temperature_min_c'], -2)
        self.assertEqual(result['temperature_max_c'], 2)
        self.assertEqual(result['precipitation_probability_max'], 70)
        self.assertEqual(result['precipitation_mm'], 2.5)
        self.assertTrue(result['fetched_at'].endswith('+09:00'))
        self.assertEqual(parse_qs(urlsplit(upstream.call_args.args[0]).query)['start_date'], ['2027-01-01'])

    @patch('backend.services.weather_forecast.urlopen')
    def test_optional_hourly_codes_do_not_change_daily_inputs(self, upstream):
        target = '2027-01-01'
        now = datetime(2026, 12, 31, 5, tzinfo=timezone.utc)
        daily = {'time': [target], 'weather_code': [63], 'temperature_2m_min': [1],
                 'temperature_2m_max': [8], 'precipitation_probability_max': [60],
                 'precipitation_sum': [3]}
        timestamps = [f'{target}T{hour:02d}:00' for hour in range(24)]
        codes = [0] * 14 + [51] * 4 + [0] * 6
        for hourly, expected in [
            ({'time': timestamps, 'weather_code': codes}, codes),
            ({'time': timestamps[:-1], 'weather_code': codes[:-1]}, None),
            ({'time': timestamps, 'weather_code': [None] + codes[1:]}, None),
            (None, None),
        ]:
            with self.subTest(hourly=hourly):
                upstream.return_value = io.StringIO(json.dumps({'daily': daily, 'hourly': hourly}))
                result = tomorrow_forecast(now)
                self.assertEqual(result['hourly_weather_codes'], expected)
                keys = ('weather_code', 'temperature_min_c', 'temperature_max_c',
                        'precipitation_probability_max', 'precipitation_mm')
                self.assertEqual([result[key] for key in keys], [63, 1, 8, 60, 3])
                self.assertEqual(parse_qs(urlsplit(upstream.call_args.args[0]).query)['hourly'], ['weather_code'])

    @patch('backend.services.weather_forecast.urlopen')
    def test_api_reports_timeout_and_incomplete_payload_without_guessing(self, upstream):
        with tempfile.TemporaryDirectory() as tmp, TestClient(create_app(Path(tmp) / 'test.sqlite3')) as client:
            with patch.dict('os.environ', {'BAKERY_STORE_REGION': '',
                                          'BAKERY_STORE_LATITUDE': '', 'BAKERY_STORE_LONGITUDE': ''}):
                upstream.side_effect = [URLError(TimeoutError()), TimeoutError, io.StringIO('{"daily":{"time":[]}}'),
                                        HTTPError('https://api.open-meteo.com/', 429, 'limit', {}, None)]
                for code in ('weather_timeout', 'weather_incomplete', 'weather_rate_limited'):
                    response = client.get('/api/forecast/weather')
                    self.assertEqual(response.status_code, 503)
                    self.assertEqual(response.json()['error']['code'], code)
                self.assertEqual(upstream.call_count, 4)

    @patch('backend.services.weather_forecast.urlopen')
    def test_default_location_and_no_cache_after_successful_retry(self, upstream):
        from datetime import timedelta
        from backend.services.weather_forecast import SEOUL

        target = (datetime.now(SEOUL).date() + timedelta(days=1)).isoformat()
        upstream.side_effect = [TimeoutError, io.StringIO(json.dumps({'daily': {
            'time': [target], 'weather_code': [0], 'temperature_2m_min': [1], 'temperature_2m_max': [8],
            'precipitation_probability_max': [0], 'precipitation_sum': [0],
        }}))]
        with tempfile.TemporaryDirectory() as tmp, TestClient(create_app(Path(tmp) / 'test.sqlite3')) as client:
            with patch.dict('os.environ', {'BAKERY_STORE_REGION': '', 'BAKERY_STORE_LATITUDE': '', 'BAKERY_STORE_LONGITUDE': ''}):
                response = client.get('/api/forecast/weather')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers['cache-control'], 'no-store')
        self.assertTrue(response.json()['default_location'])
        self.assertEqual(response.json()['region'], '서울')
        self.assertEqual([call.kwargs['timeout'] for call in upstream.call_args_list], [4, 6])
