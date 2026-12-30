const rain = new Set([51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 80, 81, 82]);
const snow = new Set([71, 73, 75, 77, 85, 86]);
const thunder = new Set([95, 96, 97, 99]);
const skies = new Map([[0, '☀️'], [1, '🌤️'], [2, '🌤️'], [3, '☁️'], [45, '🌫️'], [48, '🌫️']]);
const knownCode = code => skies.has(code) || rain.has(code) || snow.has(code) || thunder.has(code);

function rainPeriods(codes) {
  const periods = [];
  codes.forEach((code, hour) => {
    if (!rain.has(code)) return;
    const previous = periods.at(-1);
    if (previous && previous.end + 1 === hour) previous.end = hour;
    else periods.push({start: hour, end: hour});
  });
  return periods;
}

const hoursLabel = ({start, end}) => start === end ? `${start}시` : `${start}~${end}시`;

export function weatherDisplay(weather) {
  const code = weather?.weather_code;
  if (!knownCode(code) || !weather.condition) return null;
  const codes = weather.hourly_weather_codes;
  const complete = Array.isArray(codes) && codes.length === 24 && Array.from(codes).every(knownCode);
  if (thunder.has(code) || (complete && codes.some(hour => thunder.has(hour)))) {
    return {emoji: '⛈️', label: '뇌우'};
  }
  if (snow.has(code) || (complete && codes.some(hour => snow.has(hour)))) {
    return {emoji: '🌨️', label: '눈'};
  }
  const periods = complete ? rainPeriods(codes) : [];
  if (periods.some(({start, end}) => end - start + 1 >= 18)) {
    return {emoji: '🌧️', label: '종일 비'};
  }
  if (periods.length === 1) {
    const [{start, end}] = periods;
    const part = end < 6 ? '새벽' : start >= 18 ? '저녁'
      : start >= 12 && end < 18 ? '오후' : start >= 6 && end < 12 ? '오전' : '';
    return {emoji: '🌦️', label: [part, '한때 비'].filter(Boolean).join(' '),
      hours: hoursLabel(periods[0])};
  }
  if (periods.length > 1) {
    return {emoji: '🌦️', label: '간헐적 비', hours: periods.length === 2 ? periods.map(hoursLabel).join(', ') : undefined};
  }
  if (rain.has(code)) return {emoji: '🌧️', label: '비 예보'};
  return {emoji: skies.get(code), label: weather.condition};
}
