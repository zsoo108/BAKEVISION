import React, {useState} from 'react';
import WeatherSalesForecast from './WeatherSalesForecast';
import './Forecast.css';

export default function Forecast() {
  const [demoMode, setDemoMode] = useState(false);

  return <div className="forecast-page">
    <div className="page-title"><div><h1>내일 판매 예측</h1></div></div>
    <div className="forecast-modes card" role="group" aria-label="수요예측 모드">
      <button type="button" className={demoMode ? 'secondary' : undefined}
        aria-pressed={!demoMode} onClick={() => setDemoMode(false)}>실제 운영</button>
      <button type="button" className={demoMode ? undefined : 'secondary'}
        aria-pressed={demoMode} onClick={() => setDemoMode(true)}>AI 데모</button>
    </div>
    <p className="forecast-notice">
      <strong>가상 판매 데이터 기반 예측</strong>
      {' · '}
      {demoMode ? '시연용 판매 이력으로 학습한 LightGBM 결과입니다.'
        : '실제 판매 기반 예측을 준비 중입니다. 현재는 시연용 판매 이력으로 학습한 모델의 결과를 표시합니다.'}
    </p>
    <WeatherSalesForecast/>
  </div>;
}
