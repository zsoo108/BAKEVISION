"""Read-only, cached inference from explicitly trained synthetic demo artifacts."""
import hashlib
import json
import logging
import os
import threading
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
from backend.database.store import DomainError

ROOT = Path(__file__).resolve().parents[2]


class ForecastDemo:
    def __init__(self, artifact_dir=None):
        self.artifact_dir = artifact_dir or os.getenv('BAKERY_FORECAST_DEMO_DIR')
        self.lock = threading.RLock()
        self.loaded = False

    def _load(self):
        with self.lock:
            if self.loaded:
                return
            try:
                if self.artifact_dir:
                    folder = Path(self.artifact_dir).resolve()
                else:
                    active = json.loads((ROOT/'artifacts/forecast_demo/active.json').read_text(encoding='utf-8'))
                    folder = ROOT / active['artifact_dir']
                manifest = json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
                model_path, csv_path = folder/'selected.joblib', ROOT/manifest['sales_csv']
                if hashlib.sha256(model_path.read_bytes()).hexdigest() != manifest['model_sha256'] or hashlib.sha256(csv_path.read_bytes()).hexdigest() != manifest['sales_sha256']:
                    raise ValueError('Artifact hash mismatch')
                import joblib
                import pandas as pd
                from backend.services.forecast_features import FEATURES, validate_sales
                if manifest['schema_version'] != 1 or manifest['features'] != FEATURES or manifest['data_type'] != 'synthetic_demo':
                    raise ValueError('Unexpected forecast contract')
                sales = validate_sales(pd.read_csv(csv_path), manifest['catalog'])
                bundle = joblib.load(model_path)  # Only this project's locally generated artifact.
                if bundle['name'] != manifest['selected_model']:
                    raise ValueError('Model/manifest mismatch')
                per_product = json.loads(pd.read_csv(folder/'metrics_by_product.csv').to_json(orient='records', force_ascii=False))
                self.manifest, self.sales, self.bundle, self.per_product = manifest, sales, bundle, per_product
                self.loaded = True
            except FileNotFoundError:
                raise DomainError(503, 'forecast_model_missing', '수요예측 데모 모델 또는 데이터가 없습니다. 명시적 학습 스크립트를 먼저 실행하세요.') from None
            except Exception:
                logging.getLogger(__name__).exception('Forecast demo artifact loading failed')
                raise DomainError(503, 'forecast_artifact_invalid', '수요예측 모델·데이터·라이브러리 구성을 확인하세요.') from None

    def predict_history(self, days, products, origin):
        """Use observed sales as inference inputs without changing the trained bundle."""
        self._load()
        import pandas as pd
        from backend.services.forecast_features import next_day_features, predict_bundle, validate_sales

        ids = {p['class_id']: p['id'] for p in products}
        catalog = [p for p in self.manifest['catalog'] if p['class_id'] in ids]
        records = [dict(date=d['date'], class_id=p['class_id'], product_name=p['name'],
                        quantity_sold=d['quantities'].get(ids[p['class_id']], 0))
                   for d in days for p in catalog]
        history = validate_sales(pd.DataFrame(records), catalog)
        features = next_day_features(history, origin)
        # Vary only the calendar, keeping each product's actual sales history fixed.
        # Use the same predictor and rounding for tomorrow and its comparison.
        scenarios = pd.concat([features.assign(day_of_week=d, is_weekend=int(d >= 5))
                               for d in range(7)], ignore_index=True)
        estimates = predict_bundle(self.bundle, scenarios).reshape(7, len(features))
        return {ids[cid]: dict(quantity=int(estimates[d, i] + .5),
                               all_days_estimate=round(float(estimates[:, i].mean()), 1))
                for i, (cid, d) in enumerate(zip(features.class_id, features.day_of_week, strict=True))}

    def _predict_week(self, origin, items, class_id):
        import pandas as pd
        from backend.services.forecast_features import next_day_features, predict_bundle

        history = self.sales[self.sales.date <= pd.Timestamp(origin)]
        previous = items
        days = []
        for offset in range(1, 8):
            target = origin + timedelta(days=offset)
            if offset > 1:
                features = next_day_features(history, target - timedelta(days=1))
                values = predict_bundle(self.bundle, features)
                previous = [dict(class_id=int(row.class_id), product_name=row.product_name,
                                 predicted_quantity=float(value))
                            for row, value in zip(features.itertuples(), values, strict=True)]
            days.append(dict(date=target.isoformat(),
                             predicted_quantity=sum(p['predicted_quantity'] for p in previous),
                             products=[dict(class_id=p['class_id'], predicted_quantity=p['predicted_quantity'])
                                       for p in previous if class_id is None or p['class_id'] == class_id]))
            if offset < 7:
                history = pd.concat([history, pd.DataFrame([
                    dict(date=pd.Timestamp(target), class_id=p['class_id'], product_name=p['product_name'],
                         quantity_sold=p['predicted_quantity']) for p in previous
                ])], ignore_index=True)
        return dict(method='recursive', days=days)

    def predict(self, as_of: date | None = None, class_id: int | None = None, *, include_week=False):
        self._load()
        from backend.services.forecast_features import next_day_features, predict_bundle, production_quantity
        manifest = self.manifest
        latest = date.fromisoformat(manifest['data_end'])
        earliest = date.fromisoformat(manifest['splits']['train']['end'])
        origin = as_of or latest
        if not earliest <= origin <= latest:
            raise DomainError(422, 'forecast_date_unavailable', f'기준일은 {earliest}~{latest} 범위에서 선택하세요. 학습 종료일 이전 추론은 미래 정보 사용을 피하기 위해 제한합니다.')
        if class_id is not None and class_id not in {p['class_id'] for p in manifest['catalog']}:
            raise DomainError(404, 'forecast_product_not_found', '데모 학습에 등록되지 않은 클래스 ID입니다.')
        try:
            features = next_day_features(self.sales, origin)
            values = predict_bundle(self.bundle, features)
            today = self.sales[self.sales.date.dt.date == origin].set_index('class_id')
            items = [dict(class_id=int(row.class_id), product_name=row.product_name,
                          today_quantity=int(today.loc[row.class_id].quantity_sold),
                          predicted_quantity=float(value), recommended_production=production_quantity(value))
                     for row, value in zip(features.itertuples(), values, strict=True)]
            if len(items) != manifest['product_count']:
                raise ValueError('Missing product predictions')
            extra = {'week': self._predict_week(origin, items, class_id)} if include_week else {}
        except Exception:
            logging.getLogger(__name__).exception('Forecast demo inference failed')
            raise DomainError(503, 'forecast_inference_failed', '수요예측 추론에 실패했습니다. 기준일과 데이터 관측 상태를 확인하세요.') from None
        summary = dict(predicted_quantity=sum(x['predicted_quantity'] for x in items),
                       recommended_production=sum(x['recommended_production'] for x in items), product_count=len(items))
        return dict(data_type='synthetic_demo', data_label='가상 판매 데이터 기반 데모',
                    disclaimer=manifest['disclaimer'], model_name=manifest['selected_model'],
                    model_training_end=earliest.isoformat(), run_id=manifest['run_id'],
                    as_of=origin.isoformat(), target_date=(origin+timedelta(days=1)).isoformat(),
                    system_date=datetime.now(ZoneInfo('Asia/Seoul')).date().isoformat(),
                    min_as_of=earliest.isoformat(), data_start=manifest['data_start'], data_end=manifest['data_end'],
                    data_rows=manifest['row_count'], sales_csv=manifest['sales_csv'],
                    **extra, summary=summary, catalog=[dict(class_id=p['class_id'],name=p['name']) for p in manifest['catalog']],
                    products=[x for x in items if class_id is None or x['class_id']==class_id],
                    metrics=manifest['metrics'], selection_criterion=manifest['selection_criterion'],
                    per_product_metrics=[x for x in self.per_product if class_id is None or x['class_id']==class_id],
                    production_rule='max(0, ceil(predicted_quantity))', inventory_policy='당일 생산·당일 판매, 이월 재고 미고려')
