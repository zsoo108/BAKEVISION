"""Daily-sales contract shared by synthetic training and future real-data adapters.

No database access, model fitting or file writes at import time.
"""
import math
import numpy as np
import pandas as pd

FEATURES = ['class_id', 'day_of_week', 'is_weekend', 'lag_1', 'mean_7', 'mean_14', 'std_7', 'trend_recent']
REQUIRED = ['date', 'class_id', 'product_name', 'quantity_sold']


def validate_sales(frame, catalog):
    if not set(REQUIRED).issubset(frame.columns):
        raise ValueError('판매 데이터 필수 컬럼이 없습니다.')
    df = frame[REQUIRED].copy()
    if df.isna().any().any():
        raise ValueError('판매 데이터에 누락값이 있습니다.')
    df['date'] = pd.to_datetime(df['date'], format='%Y-%m-%d', errors='raise')
    if df['date'].isna().any() or (df['date'] != df['date'].dt.normalize()).any():
        raise ValueError('날짜에는 시각을 포함하지 않습니다.')
    for col in ['class_id', 'quantity_sold']:
        values = pd.to_numeric(df[col], errors='raise')
        if not np.isfinite(values).all() or (values % 1 != 0).any() or (values < 0).any():
            raise ValueError(f'{col}은 0 이상의 정수여야 합니다.')
        df[col] = values.astype('int64')
    if df.duplicated(['date', 'class_id']).any():
        raise ValueError('날짜·상품 조합이 중복되었습니다.')
    mapping = {int(p['class_id']): p['name'] for p in catalog}
    if set(df.class_id) != set(mapping):
        raise ValueError('판매 데이터와 상품 카탈로그 ID가 다릅니다.')
    if any(row.product_name != mapping[row.class_id] for row in df.itertuples()):
        raise ValueError('판매 데이터의 상품명이 카탈로그와 다릅니다.')
    # Missing observations are not silently interpreted as zero sales.
    dates = pd.date_range(df.date.min(), df.date.max(), freq='D')
    if len(df) != len(dates) * len(mapping) or not df.groupby('class_id').date.nunique().eq(len(dates)).all():
        raise ValueError('모든 상품의 일별 관측이 필요합니다. 휴무·누락을 먼저 확인하세요.')
    return df.sort_values(['class_id', 'date']).reset_index(drop=True)


def build_features(sales):
    parts = []
    for _, rows in sales.groupby('class_id', sort=True):
        g = rows.sort_values('date').copy()
        past = g.quantity_sold.shift(1)
        g['day_of_week'] = g.date.dt.day_of_week
        g['is_weekend'] = (g.day_of_week >= 5).astype(int)
        g['lag_1'] = past
        g['mean_7'] = past.rolling(7, min_periods=7).mean()
        g['mean_14'] = past.rolling(14, min_periods=14).mean()
        g['std_7'] = past.rolling(7, min_periods=7).std(ddof=0)
        g['trend_recent'] = g.mean_7 - past.shift(7).rolling(7, min_periods=7).mean()
        parts.append(g)
    return pd.concat(parts, ignore_index=True).dropna(subset=FEATURES).sort_values(['date', 'class_id']).reset_index(drop=True)


def next_day_features(sales, as_of):
    """Only rows <= as_of may influence the target (as_of + 1 day)."""
    as_of = pd.Timestamp(as_of)
    history = sales[sales.date <= as_of].copy()
    target = as_of + pd.Timedelta(days=1)
    placeholders = []
    for cid, g in history.groupby('class_id', sort=True):
        if len(g) < 14 or g.date.max() != as_of:
            raise ValueError('기준일까지 상품별 연속 14일 이상의 관측이 필요합니다.')
        placeholders.append(dict(date=target, class_id=int(cid), product_name=g.iloc[-1].product_name, quantity_sold=np.nan))
    future = build_features(pd.concat([history, pd.DataFrame(placeholders)], ignore_index=True))
    return future[future.date == target].sort_values('class_id').reset_index(drop=True)


def nonnegative(values):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError('모델이 유한한 예측값을 반환하지 않았습니다.')
    return np.maximum(0, values)


def production_quantity(value):
    return max(0, math.ceil(float(nonnegative([value])[0])))


def predict_bundle(bundle, features):
    if bundle['name'] == 'Baseline':
        raw = features['mean_7'].to_numpy()
    else:
        raw = bundle['model'].predict(features[FEATURES])
    return nonnegative(raw)


def metrics(actual, predicted):
    actual, predicted = np.asarray(actual, dtype=float), nonnegative(predicted)
    error = actual - predicted
    denominator = np.abs(actual).sum()
    return dict(n=int(len(actual)), mae=float(np.abs(error).mean()),
                rmse=float(np.sqrt(np.square(error).mean())),
                wape_percent=float(np.abs(error).sum() / denominator * 100) if denominator else None)
