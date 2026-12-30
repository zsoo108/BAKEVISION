"""Explicit, short CPU training run; never reads SQLite or touches YOLO assets."""
import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from backend.services.forecast_features import FEATURES, validate_sales, build_features, metrics, predict_bundle


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def synthetic_sales(catalog, end_date, seed=42):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=end_date, periods=120, freq='D')
    means = [34, 48, 30, 26, 37, 55, 44, 24]
    weekend = [1.15, 1.30, 1.20, 1.28, 1.14, 1.25, 1.18, 1.10]
    rows = []
    for index, product in enumerate(catalog):
        for day, date in enumerate(dates):
            level = means[index] * (1 + .0018 * day) * (weekend[index] if date.day_of_week >= 5 else 1)
            # A small weekly effect plus independent, fixed-seed sales noise.
            level += 1.5 * np.sin(day * 2 * np.pi / 7 + index / 3)
            count = max(0, int(round(level + rng.normal(0, means[index] * .12))))
            rows.append(dict(date=date.strftime('%Y-%m-%d'), class_id=product['class_id'],
                             product_name=product['name'], quantity_sold=count))
    return pd.DataFrame(rows).sort_values(['date', 'class_id']).reset_index(drop=True)


def train(end_date, seed, run_id):
    if not run_id.replace('_', '').replace('-', '').isalnum():
        raise ValueError('run-id에는 영문·숫자·_·-만 사용하세요.')
    output = ROOT / 'artifacts' / 'forecast_demo' / run_id
    data_dir = ROOT / 'data' / 'forecast_demo' / run_id
    if output.exists() or data_dir.exists():
        raise FileExistsError('기존 산출물을 보존합니다. 새로운 --run-id를 지정하세요.')
    catalog = pd.read_csv(ROOT/'products.csv').sort_values('class_id').to_dict('records')
    if len(catalog) != 8 or [p['class_id'] for p in catalog] != list(range(8)):
        raise ValueError('기존 8개 CSV 상품을 확인하세요.')
    raw = synthetic_sales(catalog, end_date, seed)
    sales = validate_sales(raw, catalog)
    frame = build_features(sales)
    dates = sorted(frame.date.unique())
    train_dates, val_dates, test_dates = dates[:-30], dates[-30:-15], dates[-15:]
    train_set = frame[frame.date.isin(train_dates)]
    val_set = frame[frame.date.isin(val_dates)]
    test_set = frame[frame.date.isin(test_dates)]
    output.mkdir(parents=True); data_dir.mkdir(parents=True)
    csv_path = data_dir/'sales.csv'
    raw.to_csv(csv_path, index=False, encoding='utf-8-sig')
    bundles = {
        'Baseline': dict(name='Baseline', model=None),
        'LightGBM': dict(name='LightGBM', model=LGBMRegressor(n_estimators=120, max_depth=3, num_leaves=7,
                       learning_rate=.06, min_child_samples=12, random_state=seed, n_jobs=2, verbosity=-1,
                       deterministic=True, force_col_wise=True)),
        'XGBoost': dict(name='XGBoost', model=XGBRegressor(n_estimators=140, max_depth=3, learning_rate=.06,
                       objective='reg:squarederror', tree_method='hist', subsample=1, colsample_bytree=1,
                       random_state=seed, n_jobs=2)),
    }
    validation = {}
    for name, bundle in bundles.items():
        if bundle['model'] is not None:
            bundle['model'].fit(train_set[FEATURES], train_set.quantity_sold)
        validation[name] = metrics(val_set.quantity_sold, predict_bundle(bundle, val_set))
    chosen = min(validation, key=lambda name: (validation[name]['wape_percent'], validation[name]['mae']))
    # Freeze the decision before any test metric is calculated.
    write_json(output/'selection_before_test.json', dict(selected_model=chosen, criterion='validation WAPE, then MAE', validation=validation))
    results, per_product, predictions = [], [], []
    for name, bundle in bundles.items():
        row = dict(model=name, validation=validation[name], test=metrics(test_set.quantity_sold, predict_bundle(bundle, test_set)))
        results.append(row)
        joblib.dump(bundle, output/f'{name.lower()}.joblib')
        for split, subset in [('validation', val_set), ('test', test_set)]:
            predicted = predict_bundle(bundle, subset)
            records = subset[['date', 'class_id', 'product_name', 'quantity_sold']].copy()
            records['predicted_quantity'] = predicted; records['model'] = name; records['split'] = split
            predictions.append(records)
            for cid, group in records.groupby('class_id'):
                per_product.append(dict(model=name, split=split, class_id=int(cid), product_name=group.iloc[0].product_name,
                                        **metrics(group.quantity_sold, group.predicted_quantity)))
    joblib.dump(bundles[chosen], output/'selected.joblib')
    reloaded = joblib.load(output/'selected.joblib')
    original = predict_bundle(bundles[chosen], test_set)
    restored = predict_bundle(reloaded, test_set)
    np.testing.assert_array_equal(original, restored)
    split_info = {}
    for name, subset in [('train', train_set), ('validation', val_set), ('test', test_set)]:
        split_info[name] = dict(start=subset.date.min().date().isoformat(), end=subset.date.max().date().isoformat(),
                                dates=int(subset.date.nunique()), rows=int(len(subset)))
    manifest = dict(schema_version=1, data_type='synthetic_demo', run_id=run_id, seed=seed,
                    data_start=sales.date.min().date().isoformat(), data_end=sales.date.max().date().isoformat(),
                    row_count=int(len(raw)), product_count=8, features=FEATURES, catalog=catalog,
                    sales_csv=str(csv_path.relative_to(ROOT)).replace('\\','/'),
                    sales_sha256=hashlib.sha256(csv_path.read_bytes()).hexdigest(),
                    model_sha256=hashlib.sha256((output/'selected.joblib').read_bytes()).hexdigest(),
                    selected_model=chosen, selection_criterion='validation WAPE, then MAE', metrics=results,
                    splits=split_info, reload_max_abs_error=float(np.max(np.abs(original-restored))),
                    versions={name:importlib.metadata.version(name) for name in ['numpy','pandas','scikit-learn','lightgbm','xgboost','joblib']},
                    python=platform.python_version(), model_fit_policy='Train only; validation selects; test is evaluated once after selection. No refit on test.',
                    evaluation_protocol='One-day rolling evaluation using only actual observations strictly before each target date.',
                    disclaimer='가상 판매 데이터 기반 데모이며 실제 매장 예측 정확도를 보장하지 않습니다. 판매량은 품절로 가려진 잠재 수요와 다릅니다.')
    write_json(output/'manifest.json', manifest)
    pd.DataFrame(per_product).to_csv(output/'metrics_by_product.csv', index=False, encoding='utf-8-sig')
    pd.concat(predictions).to_csv(output/'evaluation_predictions.csv', index=False, encoding='utf-8-sig')
    frame.to_csv(output/'features_audit.csv', index=False, encoding='utf-8-sig')
    write_json(output.parent/'active.json', dict(artifact_dir=str(output.relative_to(ROOT)).replace('\\','/')))
    print(json.dumps(dict(run_id=run_id, rows=len(raw), selected_model=chosen, splits=split_info, metrics=results), ensure_ascii=False, indent=2))
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--end-date', default=datetime.now(ZoneInfo('Asia/Seoul')).date().isoformat())
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--run-id', default='20261116_seed42_v1')
    args = parser.parse_args()
    train(args.end_date, args.seed, args.run_id)
