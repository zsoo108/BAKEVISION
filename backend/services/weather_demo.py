"""Separate synthetic-sales models for tomorrow's live weather snapshot."""
import json
import logging
import math
from datetime import date
from functools import lru_cache
from pathlib import Path

from backend.database.store import DomainError

ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = ROOT / 'artifacts/forecast_weather_demo/seed42_v1'
BASE_FEATURES = ['class_id', 'day_of_week', 'is_weekend', 'season_sin', 'season_cos']
WEATHER_FEATURES = BASE_FEATURES + ['temperature_c', 'precipitation_mm', 'weather_group']


def weather_group(code):
    if code in (71, 73, 75, 77, 85, 86):
        return 3
    if code >= 51:
        return 2
    return int(code >= 2)


def features_for(day, class_id):
    season = (day.timetuple().tm_yday - 1) * math.tau / 365.25
    return dict(class_id=class_id, day_of_week=day.weekday(), is_weekend=int(day.weekday() >= 5),
                season_sin=math.sin(season), season_cos=math.cos(season))


@lru_cache(maxsize=1)
def load_models(folder):
    import lightgbm as lgb

    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    base = lgb.Booster(model_str=(folder / 'base.txt').read_text(encoding='utf-8'))
    weather = lgb.Booster(model_str=(folder / 'weather.txt').read_text(encoding='utf-8'))
    if (manifest['data_type'] != 'synthetic_weather_demo' or base.feature_name() != BASE_FEATURES
            or weather.feature_name() != WEATHER_FEATURES
            or [p['class_id'] for p in manifest['catalog']] != list(range(8))):
        raise ValueError('Invalid weather demo artifact')
    return manifest, base, weather


def prediction_rows(catalog, baseline, with_weather):
    rows = []
    for product, base, adjusted in zip(catalog, baseline, with_weather, strict=True):
        if not (math.isfinite(base) and math.isfinite(adjusted)):
            raise ValueError('Nonfinite forecast')
        base = math.floor(max(0, base) + 0.5)
        adjusted = math.floor(max(0, adjusted) + 0.5)
        rows.append(dict(class_id=product['class_id'], product_name=product['name'], base=base, adjusted=adjusted,
                         change=adjusted - base, recommended_production=adjusted))
    return rows


def predict_weather_demo(forecast, folder=ARTIFACT):
    try:
        import pandas as pd

        manifest, base, weather = load_models(folder)
        day = date.fromisoformat(forecast['date'])
        catalog = manifest['catalog']
        # Some KMA forecasts give a range (e.g. under 1 mm). Let the model
        # handle the missing numeric feature instead of making up a daily total.
        rain = forecast['precipitation_mm']
        frame = pd.DataFrame([features_for(day, p['class_id']) for p in catalog]).assign(
            temperature_c=(forecast['temperature_min_c'] + forecast['temperature_max_c']) / 2,
            precipitation_mm=math.nan if rain is None else rain,
            weather_group=weather_group(forecast['weather_code']))
        rows = prediction_rows(catalog, base.predict(frame[BASE_FEATURES], num_threads=1),
                               weather.predict(frame[WEATHER_FEATURES], num_threads=1))
    except (FileNotFoundError, ImportError):
        raise DomainError(503, 'weather_demo_model_missing', '날씨 기반 AI 데모 모델 또는 실행 환경을 준비해야 합니다.') from None
    except Exception:
        logging.getLogger(__name__).exception('Weather demo prediction failed')
        raise DomainError(503, 'weather_demo_prediction_failed', '날씨 기반 AI 데모 예측값을 계산하지 못했습니다.') from None
    return dict(data_type=manifest['data_type'], target_date=forecast['date'], products=rows)
