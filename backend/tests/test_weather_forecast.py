"""Local fixtures only. Never read a real service key or contact KMA."""
import io
import json
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit
from urllib.error import HTTPError

from fastapi.testclient import TestClient

from backend.database.store import DomainError
from backend.main import create_app
from backend.services import weather_forecast as kma


def forecast_response(url, *, temperature=(-3, 8), omit=None, pcp='2.5mm'):
    q = parse_qs(urlsplit(url).query)
    issued = datetime.strptime(q['base_date'][0] + q['base_time'][0], '%Y%m%d%H%M')
    rows = []
    for offset in (1, 2):
        day = (issued + timedelta(days=offset)).strftime('%Y%m%d')
        for hour in range(24):
            fields = dict(SKY='3', PTY='2' if hour == 15 else '0',
                          POP='70' if hour == 15 else '0', PCP=pcp if hour == 15 else '강수없음')
            if hour == 6:
                fields['TMN'] = temperature[0]
            if hour == 15:
                fields['TMX'] = temperature[1]
            for field, value in fields.items():
                if omit == (hour, field):
                    continue
                rows.append(dict(category=field, fcstValue=str(value), fcstDate=day, fcstTime=f'{hour:02}00',
                                 baseDate=q['base_date'][0], baseTime=q['base_time'][0],
                                 nx=int(q['nx'][0]), ny=int(q['ny'][0])))
    return io.BytesIO(json.dumps(dict(response=dict(header=dict(resultCode='00'),
                                                   body=dict(items=dict(item=rows))))).encode())


class WeatherForecastTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {
            'KMA_SERVICE_KEY': 'dummy%2B%2F%3D', 'BAKERY_STORE_REGION': '',
            'BAKERY_STORE_LATITUDE': '', 'BAKERY_STORE_LONGITUDE': '',
        }))
        self.file = self.enterContext(patch.object(kma, 'dotenv_values', return_value={}))
        self.upstream = self.enterContext(patch.object(kma, 'urlopen'))
        self.upstream.side_effect = lambda url, timeout: forecast_response(url)
        self.now = datetime(2026, 12, 30, 16, tzinfo=timezone.utc)

    def fetch(self):
        return kma.tomorrow_forecast(self.now, region_code='4111700000')

    def query(self):
        return parse_qs(urlsplit(self.upstream.call_args.args[0]).query)

    def test_year_boundary_grid_hourly_and_encoded_key(self):
        data = self.fetch()
        self.file.assert_not_called()
        self.assertEqual(data['source'], '기상청')
        self.assertEqual(data['region'], '경기도 수원시 영통구')
        self.assertEqual(data['date'], '2027-01-01')
        self.assertEqual(data['issued_at'], '2026-12-30T23:00:00+09:00')
        self.assertEqual(data['temperature_min_c'], -3)
        self.assertEqual(data['temperature_max_c'], 8)
        self.assertEqual(data['precipitation_probability_max'], 70)
        self.assertEqual(data['precipitation_mm'], 2.5)
        self.assertEqual(data['hourly_weather_codes'], [2]*15 + [68] + [2]*8)
        self.assertEqual(data['condition'], '비/눈')
        self.assertEqual(self.query()['serviceKey'], ['dummy+/='])
        self.assertEqual([self.query()[key][0] for key in ('nx', 'ny')], ['61', '120'])

    def test_midnight_and_publication_delay(self):
        day = datetime(2027, 3, 1, tzinfo=kma.SEOUL)
        for minute, stamp in [(0, '022823'), (120, '022823'), (129, '022823'),
                              (130, '030102'), (309, '030102'), (310, '030105')]:
            self.assertEqual(kma._issue_time(day + timedelta(minutes=minute)).strftime('%m%d%H'), stamp)

    def test_no_location_and_missing_key_make_no_calls(self):
        for region, code in [(None, 'weather_location_missing'), ('unknown', 'unknown_region'),
                             ('4111700000', 'weather_key_missing')]:
            with patch.dict(os.environ, {'KMA_SERVICE_KEY': ''}), self.assertRaises(DomainError) as exc:
                kma.tomorrow_forecast(self.now, region_code=region)
            self.assertEqual(exc.exception.code, code)
        self.upstream.assert_not_called()
        self.assertEqual([c.args[0] for c in self.file.call_args_list],
                         [kma.ENV_FILE, kma.ENV_FILE.parent.parent / '.env'])

    def test_shared_key_is_used_only_when_project_key_is_empty(self):
        with patch.dict(os.environ, {'KMA_SERVICE_KEY': ''}):
            self.file.side_effect = [{'KMA_SERVICE_KEY': ''}, {'KMA_SERVICE_KEY':'test%2B'}]
            self.assertEqual(kma._service_key(), 'test+')
            self.file.reset_mock()
            self.file.side_effect = [{'KMA_SERVICE_KEY': 'local'}]
            self.assertEqual(kma._service_key(), 'local')
            self.file.assert_called_once_with(kma.ENV_FILE, encoding='utf-8-sig', interpolate=False)

    def test_nearest_region_and_decoded_key_from_project_env(self):
        self.file.return_value = {'KMA_SERVICE_KEY': 'test+/='}
        with patch.dict(os.environ, {'BAKERY_STORE_LATITUDE': '35.16001', 'BAKERY_STORE_LONGITUDE': '129.16582',
                                     'KMA_SERVICE_KEY': ''}):
            self.assertEqual(kma.region_name(), '부산광역시 해운대구')
            kma.tomorrow_forecast(self.now)
        self.assertEqual(self.query()['serviceKey'], ['test+/='])
        self.assertEqual([self.query()[key][0] for key in ('nx', 'ny')], ['99', '75'])

    def test_interval_amount_is_not_reported_as_exact(self):
        for pcp, low, high in [('1.0mm 미만', 0, 1), ('30.0~50.0mm', 30, 50), ('50.0mm 이상', 50, None)]:
            self.upstream.side_effect = lambda url, timeout: forecast_response(url, pcp=pcp)
            data = self.fetch()
            self.assertIsNone(data['precipitation_mm'])
            self.assertEqual((data['precipitation_min_mm'], data['precipitation_max_mm']), (low, high))
        self.upstream.side_effect = lambda url, timeout: forecast_response(url, omit=(7, 'PCP'))
        self.assertIsNone(self.fetch()['precipitation_mm'])

    def test_malformed_or_rejected_data(self):
        for response, code in [
            (lambda url, timeout: forecast_response(url, omit=(15, 'TMX')), 'weather_incomplete'),
            (lambda url, timeout: forecast_response(url, omit=(3, 'POP')), 'weather_incomplete'),
            ([TimeoutError(), TimeoutError()], 'weather_timeout'),
            (HTTPError('fake', 429, 'error', {}, None), 'weather_rate_limited'),
            ([io.StringIO('<err><returnReasonCode>30</returnReasonCode></err>')], 'weather_auth_failed'),
            ([io.StringIO('{"response":{"header":{"resultCode":"22"}}}')], 'weather_rate_limited'),
        ]:
            self.upstream.side_effect = response
            with self.assertRaises(DomainError) as exc:
                self.fetch()
            self.assertEqual(exc.exception.code, code)
            self.assertNotIn('dummy', exc.exception.message)

    def test_delayed_issue_uses_previous_available_run(self):
        def delayed(url, timeout):
            if self.upstream.call_count == 1:
                return io.StringIO('{"response":{"header":{"resultCode":"03"}}}')
            return forecast_response(url)
        self.upstream.side_effect = delayed
        self.assertEqual(self.fetch()['issued_at'], '2026-12-30T20:00:00+09:00')

    def test_forecast_location_switch(self):
        with tempfile.TemporaryDirectory() as tmp, TestClient(create_app(Path(tmp)/'region.db')) as client:
            locations = client.get('/api/forecast/regions').json()['regions']
            self.assertEqual(len(locations), len({r['code'] for r in locations}))
            self.assertIn(dict(code='4111700000', latitude=37.25631, longitude=127.04863), locations)
            path = '/api/forecast/tomorrow'
            self.assertEqual(client.get(path, params={'region': 'nope'}).status_code, 422)
            self.upstream.assert_not_called()
            for code, point in [('1168000000', ('61', '126')), ('2635000000', ('99', '75'))]:
                response = client.get(path, params={'region': code})
                self.assertEqual(response.status_code, 200)
                data = response.json()
                self.assertEqual(data['region_code'], code)
                self.assertEqual(data['weather']['region'], kma.region_name(code))
                self.assertEqual(sum(p['weather_applied'] for p in data['products']), 8)
                self.assertEqual(len(data['products']), 14)
                q = self.query()
                self.assertEqual((q['nx'][0], q['ny'][0]), point)
