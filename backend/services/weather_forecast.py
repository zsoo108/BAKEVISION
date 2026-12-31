"""KMA short-term forecasts for the selected store, in Korea Standard Time."""
import csv
import json
import math
import os
import re
import ssl
from datetime import datetime, timedelta
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urlencode
from urllib.request import urlopen
from zoneinfo import ZoneInfo

from dotenv import dotenv_values

from backend.database.store import DomainError

SEOUL = ZoneInfo('Asia/Seoul')
ENDPOINT = 'https://apis.data.go.kr/1360000/VilageFcstInfoService_2.0/getVilageFcst'
ENV_FILE = Path(__file__).resolve().parents[2] / '.env'
# Preserve the code vocabulary shared by the sales model and weather display.
SKY = {'1': 0, '3': 2, '4': 3}
PTY = {'1': 61, '2': 68, '3': 71, '4': 80}
CONDITIONS = {0: '맑음', 2: '구름 많음', 3: '흐림', 61: '비', 68: '비/눈', 71: '눈', 80: '소나기'}

# Korea Meteorological Administration, 2026-10 grid coordinates (KOGL type 1).
# https://www.data.go.kr/data/15084084/openapi.do
with Path(__file__).with_name('forecast_regions.csv').open(encoding='utf-8') as source:
    REGIONS = {r['code']: r for r in csv.DictReader(source)}


def region_choices():
    # Only public forecast points travel to the browser. Device coordinates stay there.
    return dict(regions=[dict(code=code, latitude=float(r['latitude']), longitude=float(r['longitude']))
                         for code, r in REGIONS.items() if r['district'] or r['province'] == '세종특별자치시'])


def _point(region_code):
    if region_code is not None:
        point = REGIONS.get(region_code)
        if not point:
            raise DomainError(422, 'unknown_region', '예보 지점을 확인할 수 없습니다.')
    else:
        latitude = os.getenv('BAKERY_STORE_LATITUDE', '').strip()
        longitude = os.getenv('BAKERY_STORE_LONGITUDE', '').strip()
        if not latitude and not longitude:
            raise DomainError(503, 'weather_location_missing', '매장 위치를 설정해 주세요.')
        try:
            lat, lon = float(latitude), float(longitude)
            if not (32 <= lat <= 39.5 and 124 <= lon <= 132.5):
                raise ValueError
        except ValueError:
            raise DomainError(503, 'weather_location_invalid', '매장 위도·경도 설정을 확인하세요.') from None
        scale = math.cos(math.radians(lat))
        point = min(REGIONS.values(), key=lambda p: (float(p['latitude']) - lat)**2 +
                    ((float(p['longitude']) - lon) * scale)**2)
    name = ' '.join(filter(None, (point['province'], point['district'])))
    return name, point['nx'], point['ny']


def region_name(region_code=None):
    return _point(region_code)[0]


def _service_key():
    key = os.getenv('KMA_SERVICE_KEY', '').strip()
    # The Windows launcher shares the workspace one level above the project.
    for path in (ENV_FILE, ENV_FILE.parent.parent / '.env'):
        if key:
            break
        try:
            fields = dotenv_values(path, encoding='utf-8-sig', interpolate=False)
        except (OSError, UnicodeError):
            continue
        key = (fields.get('KMA_SERVICE_KEY') or '').strip()
    if not key:
        raise DomainError(503, 'weather_key_missing', '기상청 인증키가 없어 판매 기록으로만 예측합니다.')
    # The portal supplies encoded and decoded variants. Keep literal plus signs intact.
    return unquote(key)


def _issue_time(now):
    # KST runs at 02, 05, ..., 23. Give publication ten minutes to propagate.
    ready = now - timedelta(minutes=10)
    return ready.replace(minute=0, second=0, microsecond=0) - timedelta(hours=(ready.hour - 2) % 3)


def _provider_error(code):
    if code in ('20', '21', '30', '31', '32', '401', '403'):
        return DomainError(503, 'weather_auth_failed', '기상청 단기예보 인증키와 활용 승인을 확인하세요.')
    if code in ('22', '429'):
        return DomainError(503, 'weather_rate_limited', '기상청 조회 한도에 도달했습니다.')
    if code == '03':
        return DomainError(503, 'weather_no_data', '해당 시각의 기상청 예보가 없습니다.')
    return DomainError(503, 'weather_unavailable', '기상청 예보를 불러올 수 없습니다.')


def _fetch_forecast(url):
    # Neither upstream messages nor HTTP exceptions are logged: both can contain credentials.
    for attempt, timeout in enumerate((4, 6)):
        try:
            with urlopen(url, timeout=timeout) as response:
                content = response.read()
            if isinstance(content, bytes):
                content = content.decode('utf-8-sig')
            if content.lstrip().startswith('<'):
                # The gateway may send XML errors even for JSON requests.
                code = re.search(r'<(?:returnReasonCode|resultCode)>\s*(\d+)', content)
                raise _provider_error(code[1] if code else '')
            return json.loads(content)['response']
        except (UnicodeError, ValueError, KeyError, TypeError):
            raise DomainError(503, 'weather_incomplete', '기상청 예보 응답을 확인할 수 없습니다.') from None
        except (OSError, HTTPException) as error:
            reason = error.reason if isinstance(error, URLError) else error
            status = error.code if isinstance(error, HTTPError) else None
            if attempt == 0 and (isinstance(reason, TimeoutError) or status in (502, 503, 504)):
                continue
            if isinstance(reason, ssl.SSLCertVerificationError):
                raise DomainError(503, 'weather_tls_error', '기상청 서버 인증서를 확인하지 못했습니다.') from None
            if isinstance(reason, TimeoutError):
                raise DomainError(503, 'weather_timeout', '기상청 예보 응답 시간이 초과됐습니다.') from None
            raise _provider_error(str(status)) from None


def _precipitation(values):
    """Return exact sum only when all 24 observations are quantitative."""
    low = high = 0.0
    for value in values:
        if value is None:
            return None, None, None
        text = re.sub(r'\s+|mm', '', value)
        if text == '강수없음':
            continue
        match = re.fullmatch(r'(\d+(?:\.\d+)?)(미만|이상|~(\d+(?:\.\d+)?))?', text)
        if not match:
            raise ValueError
        amount = float(match[1])
        low += 0 if match[2] == '미만' else amount
        high += math.inf if match[2] == '이상' else float(match[3] or amount)
        if low > high:
            raise ValueError
    return (round(low, 2) if low == high else None, round(low, 2),
            round(high, 2) if math.isfinite(high) else None)


def _daily(response, issued, target, nx, ny):
    code = str(response['header']['resultCode'])
    if code not in ('00', '0'):
        raise _provider_error(code)
    hourly = [{} for _ in range(24)]
    temperatures = {}
    previous = (target - timedelta(days=1)).strftime('%Y%m%d')
    wanted = target.strftime('%Y%m%d')
    for row in response['body']['items']['item']:
        day, stamp = row['fcstDate'], row['fcstTime']
        if day == previous and stamp == '2400':
            day, stamp = wanted, '0000'
        if day != wanted or stamp == '2400':
            continue
        if (row['baseDate'] != issued.strftime('%Y%m%d') or row['baseTime'] != issued.strftime('%H%M')
                or str(row['nx']) != str(nx) or str(row['ny']) != str(ny) or not re.fullmatch(r'\d\d00', stamp)):
            raise ValueError
        field, value = row['category'], str(row['fcstValue']).strip()
        if field in ('TMN', 'TMX'):
            temperatures[field] = float(value)
        else:
            hourly[int(stamp[:2])][field] = value
    low, high = temperatures['TMN'], temperatures['TMX']
    if not -100 < low <= high < 100:
        raise ValueError
    probs = [int(h['POP']) for h in hourly]
    if not all(0 <= p <= 100 for p in probs):
        raise ValueError
    codes = [SKY[h['SKY']] if h['PTY'] == '0' else PTY[h['PTY']] for h in hourly]
    representative = next((c for c in (68, 71, 80, 61) if c in codes), max(codes, key=codes.count))
    exact, minimum, maximum = _precipitation(h.get('PCP') for h in hourly)
    return dict(condition=CONDITIONS[representative], weather_code=representative,
                temperature_min_c=low, temperature_max_c=high, precipitation_probability_max=max(probs),
                precipitation_mm=exact, precipitation_min_mm=minimum, precipitation_max_mm=maximum,
                hourly_weather_codes=codes)


def tomorrow_forecast(now=None, *, region_code=None):
    requested = now.astimezone(SEOUL) if now is not None else datetime.now(SEOUL)
    region, nx, ny = _point(region_code)
    key = _service_key()
    target = requested.date() + timedelta(days=1)
    issued = _issue_time(requested)
    for attempt in range(2):
        params = urlencode(dict(serviceKey=key, pageNo=1, numOfRows=1000, dataType='JSON',
                                base_date=issued.strftime('%Y%m%d'), base_time=issued.strftime('%H%M'),
                                nx=nx, ny=ny))
        try:
            response = _fetch_forecast(f'{ENDPOINT}?{params}')
            daily = _daily(response, issued, target, nx, ny)
            return dict(source='기상청', region=region, default_location=False, date=target.isoformat(),
                        issued_at=issued.isoformat(timespec='seconds'),
                        fetched_at=datetime.now(SEOUL).isoformat(timespec='seconds'), **daily)
        except DomainError as error:
            if error.code != 'weather_no_data' or attempt:
                raise
            issued -= timedelta(hours=3)
        except (ValueError, TypeError, KeyError, IndexError, OverflowError):
            raise DomainError(503, 'weather_incomplete', '기상청 내일 예보에 필요한 항목이 없습니다.') from None
