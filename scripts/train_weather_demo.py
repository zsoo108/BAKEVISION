"""Build versioned weather demo data and paired CPU LightGBM models."""
import argparse
import json
from datetime import date, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from backend.services.forecast_features import metrics
from backend.services.weather_demo import ARTIFACT, BASE_FEATURES, ROOT, WEATHER_FEATURES, features_for, weather_group

START, END = date(2024, 1, 1), date(2025, 12, 31)
TRAIN_END = '2025-08-31'
BASE_SOURCE = ROOT / 'artifacts/forecast_demo/20261116_seed42_v1/manifest.json'
RAIN_EFFECT = (0.18, 0.23, 0.11, 0.12, 0.08, 0.20, 0.13, 0.07)
HEAT_EFFECT = (-0.002, -0.009, -0.011, 0.002, -0.009, -0.002, -0.006, -0.005)


def generate(catalog, medians, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for offset in range((END - START).days + 1):
        day = START + timedelta(days=offset)
        season = features_for(day, 0)['season_cos']
        temperature = round(13 - 14 * season + rng.normal(0, 3), 1)
        wet = rng.random() < 0.32 - 0.12 * season
        precipitation = round(rng.gamma(1.8, 5) + 0.2, 1) if wet else 0.0
        code = (73 if temperature <= 0 else 63) if wet else int(rng.choice([0, 1, 2, 3]))
        group = weather_group(code)
        for product in catalog:
            sku = product['class_id']
            features = features_for(day, sku)
            base = medians[sku] * (1 + 0.19 * features['is_weekend'] + (0.08 + sku * 0.005) * season)
            effect = (1 - RAIN_EFFECT[sku] * min(precipitation / 12, 2) - 0.12 * (group == 3)
                      + HEAT_EFFECT[sku] * max(temperature - 23, 0))
            quantity = max(0, round(base * effect + rng.normal(0, 1.6)))
            rows.append(dict(date=day.isoformat(), product_name=product['name'], **features, weather_code=code,
                             weather_group=group, temperature_c=temperature, precipitation_mm=precipitation,
                             quantity_sold=quantity))
    return pd.DataFrame(rows)


def time_split(frame):
    return frame[frame.date <= TRAIN_END], frame[frame.date > TRAIN_END]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/forecast_weather_demo/seed42_v1/sales.csv')
    parser.add_argument('--output', type=Path, default=ARTIFACT)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Choose a new output directory to preserve existing model artifacts.')
    source = json.loads(BASE_SOURCE.read_text(encoding='utf-8'))
    medians = pd.read_csv(ROOT / source['sales_csv']).groupby('class_id').quantity_sold.median()
    frame = generate(source['catalog'], medians)
    train, validation = time_split(frame)
    csv = frame.to_csv(index=False, lineterminator='\n', float_format='%.10g').encode('utf-8')
    if args.data.exists() and args.data.read_bytes() != csv:
        parser.error('Choose a new data path to preserve the existing CSV.')
    scores, boosters = {}, {}
    params = dict(n_estimators=130, learning_rate=0.06, num_leaves=22, n_jobs=1, random_state=42,
                  deterministic=True, force_col_wise=True, verbosity=-1)
    for name, columns in [('base', BASE_FEATURES), ('weather', WEATHER_FEATURES)]:
        categories = [col for col in ('class_id', 'day_of_week', 'weather_group') if col in columns]
        model = lgb.LGBMRegressor(**params).fit(train[columns], train.quantity_sold, categorical_feature=categories)
        scores[name] = metrics(validation.quantity_sold, model.predict(validation[columns], num_threads=1))
        boosters[name] = model.booster_.model_to_string()
    manifest = dict(data_type='synthetic_weather_demo', seed=42, lightgbm=lgb.__version__, catalog=source['catalog'],
                    train=dict(start=train.date.min(), end=train.date.max(), rows=len(train)),
                    validation=dict(start=validation.date.min(), end=validation.date.max(), rows=len(validation)),
                    metrics=scores, training_parameters=params)
    args.output.mkdir(parents=True, exist_ok=True)
    args.data.parent.mkdir(parents=True, exist_ok=True)
    if not args.data.exists():
        with args.data.open('xb') as stream:
            stream.write(csv)
    for name, booster in boosters.items():
        with (args.output / f'{name}.txt').open('x', encoding='utf-8') as stream:
            stream.write(booster)
    with (args.output / 'manifest.json').open('x', encoding='utf-8') as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
    print(json.dumps(scores, indent=2))


if __name__ == '__main__':
    main()
