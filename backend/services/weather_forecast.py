"""Read-only daily forecast for the store, in Korea Standard Time."""
import json
import logging
import math
import os
import ssl
from datetime import datetime, timedelta
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen
from zoneinfo import ZoneInfo

from backend.database.store import DomainError

SEOUL = ZoneInfo('Asia/Seoul')
ENDPOINT = 'https://api.open-meteo.com/v1/forecast'
FIELDS = ('weather_code', 'temperature_2m_min', 'temperature_2m_max',
          'precipitation_probability_max', 'precipitation_sum')
CONDITIONS = {
    0: '맑음', 1: '대체로 맑음', 2: '구름 조금', 3: '흐림',
    45: '안개', 48: '안개', 51: '이슬비', 53: '이슬비', 55: '이슬비',
    56: '어는 이슬비', 57: '어는 이슬비', 61: '비', 63: '비', 65: '비',
    66: '어는 비', 67: '어는 비', 71: '눈', 73: '눈', 75: '눈', 77: '눈',
    80: '소나기', 81: '소나기', 82: '소나기', 85: '눈 소나기', 86: '눈 소나기',
    95: '뇌우', 96: '뇌우 및 우박', 99: '뇌우 및 우박',
}

logger = logging.getLogger(__name__)


def _fetch_forecast(url):
    # Retry only a transient upstream failure, with a separate timeout for each attempt.
    for attempt, timeout in enumerate((4, 6)):
        try:
            with urlopen(url, timeout=timeout) as response:
                return json.load(response)
        except (OSError, HTTPException) as error:
            reason = error.reason if isinstance(error, URLError) else error
            status = error.code if isinstance(error, HTTPError) else None
            logger.warning('Open-Meteo request failed (%s, HTTP %s)', type(reason).__name__, status)
            temporary = isinstance(reason, TimeoutError) or status in (502, 503, 504)
            if temporary and attempt == 0:
                continue
            if isinstance(reason, ssl.SSLCertVerificationError):
                raise DomainError(503, 'weather_tls_error', '날씨 서버의 인증서를 확인하지 못했습니다. 서버 인증서 설정을 확인하세요.') from None
            if isinstance(reason, TimeoutError):
                raise DomainError(503, 'weather_timeout', '날씨 서버 응답 시간이 초과됐습니다. 잠시 후 다시 시도하세요.') from None
            if status == 429:
                raise DomainError(503, 'weather_rate_limited', '날씨 서버 조회 한도에 도달했습니다. 잠시 후 다시 시도하세요.') from None
            raise DomainError(503, 'weather_unavailable', '날씨 서버에 연결하지 못했습니다. 잠시 후 다시 시도하세요.') from None


def tomorrow_forecast(now=None):
    requested_at = now.astimezone(SEOUL) if now is not None else datetime.now(SEOUL)
    target = (requested_at.date() + timedelta(days=1)).isoformat()
    region, latitude, longitude = (os.getenv(key, '').strip() for key in
                                   ('BAKERY_STORE_REGION', 'BAKERY_STORE_LATITUDE', 'BAKERY_STORE_LONGITUDE'))
    default_location = not any((region, latitude, longitude))
    if default_location:
        region, latitude, longitude = '서울', '37.5665', '126.9780'
    try:
        latitude, longitude = float(latitude), float(longitude)
        if not region or not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
            raise ValueError('Invalid store location')
    except ValueError:
        raise DomainError(503, 'weather_location_invalid', '매장 지역과 위도·경도 설정을 모두 확인하세요.') from None

    params = urlencode(dict(latitude=latitude, longitude=longitude, timezone=SEOUL.key,
                            start_date=target, end_date=target, daily=','.join(FIELDS), hourly='weather_code'))
    try:
        payload = _fetch_forecast(f'{ENDPOINT}?{params}')
        daily = payload['daily']
        if not all(isinstance(daily[key], list) for key in ('time', *FIELDS)):
            raise ValueError('Invalid daily series')
        index = daily['time'].index(target)
        code, low, high, probability, total = (daily[key][index] for key in FIELDS)
        if any(type(value) not in (int, float) or not math.isfinite(value)
               for value in (code, low, high, probability, total)):
            raise ValueError('Missing daily observations')
        if low > high or not 0 <= probability <= 100 or total < 0:
            raise ValueError('Invalid daily observations')
        condition = CONDITIONS[code]
    except (ValueError, TypeError, KeyError, IndexError, OverflowError):
        raise DomainError(503, 'weather_incomplete', '내일 예보에 필요한 항목이 없습니다. 잠시 후 다시 시도하세요.') from None

    hourly = payload.get('hourly')
    hourly_codes = None
    # Hourly codes supplement the display. The daily forecast is still usable without them.
    if isinstance(hourly, dict):
        timestamps = [f'{target}T{hour:02d}:00' for hour in range(24)]
        codes = hourly.get('weather_code')
        if (hourly.get('time') == timestamps and isinstance(codes, list) and len(codes) == 24
                and all(type(value) is int and (value in CONDITIONS or value == 97) for value in codes)):
            hourly_codes = codes

    return dict(source='Open-Meteo', region=region, default_location=default_location, date=target,
                condition=condition, weather_code=int(code), temperature_min_c=low, temperature_max_c=high,
                precipitation_probability_max=probability, precipitation_mm=total,
                hourly_weather_codes=hourly_codes,
                fetched_at=datetime.now(SEOUL).isoformat(timespec='seconds'))
