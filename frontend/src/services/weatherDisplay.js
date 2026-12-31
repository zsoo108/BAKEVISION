const rain = new Set([51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 80, 81, 82]);
const snow = new Set([71, 73, 75, 77, 85, 86]);
const thunder = new Set([95, 96, 97, 99]);
const skies = new Map([[0, '☀️'], [1, '🌤️'], [2, '🌤️'], [3, '☁️'], [45, '🌫️'], [48, '🌫️']]);
const knownCode = code => code === 68 || skies.has(code) || rain.has(code) || snow.has(code) || thunder.has(code);

function rainPeriods(codes, includeSnow = false) {
  const periods = [];
  codes.forEach((code, hour) => {
    if (!rain.has(code) && !(includeSnow && (code === 68 || snow.has(code)))) return;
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
  if (code === 68 || (complete && (codes.includes(68) ||
      (codes.some(hour => rain.has(hour)) && codes.some(hour => snow.has(hour)))))) {
    const spans = complete ? rainPeriods(codes, true) : [];
    return {emoji: '🌨️', label: '비 또는 눈',
      ...(spans.length && spans.length <= 2 ? {hours: spans.map(hoursLabel).join(', ')} : {})};
  }
  if (snow.has(code) || (complete && codes.some(hour => snow.has(hour)))) {
    return {emoji: '🌨️', label: '눈'};
  }
  if (code === 80 && complete && codes.filter(hour => rain.has(hour)).every(hour => hour === 80) && codes.includes(80)) {
    const showers = rainPeriods(codes);
    return {emoji: '🌦️', label: '소나기', hours: showers.length <= 2 ? showers.map(hoursLabel).join(', ') : undefined};
  }
  const periods = complete ? rainPeriods(codes) : [];
  if (periods.some(({start, end}) => end - start + 1 >= 18)) {
    return {emoji: '🌧️', label: '종일 비'};
  }
  if (periods.length === 1) {
    const [{start, end}] = periods;
    const part = end < 6 ? '새벽' : start >= 18 ? '저녁'
      : start >= 12 && end < 18 ? '오후' : start >= 6 && end < 12 ? '오전' : '';
    const drizzle = codes.slice(start, end + 1).every(value => [51,53,55].includes(value));
    return {emoji: '🌦️', label: [part, drizzle ? '이슬비' : '한때 비'].filter(Boolean).join(' '),
      hours: hoursLabel(periods[0])};
  }
  if (periods.length > 1) {
    return {emoji: '🌦️', label: '간헐적 비', hours: periods.length === 2 ? periods.map(hoursLabel).join(', ') : undefined};
  }
  if (rain.has(code)) return {emoji: '🌧️', label: '비 예보'};
  return {emoji: skies.get(code), label: weather.condition};
}

// The first dry hourly slot is an approximate end, not an exact stop time.
export function precipitationSchedule(weather) {
  const codes = weather?.hourly_weather_codes;
  if (!Array.isArray(codes) || codes.length !== 24 || !Array.from(codes).every(knownCode)) return [];
  const events = [];
  let previous = '';
  for (const [hour, code] of codes.entries()) {
    const type = code === 68 ? '비·눈' : snow.has(code) ? '눈'
      : code === 80 ? '소나기' : rain.has(code) ? '비' : '';
    if (previous === type) continue;
    if (!type) events.push([hour + '시쯤', '그침']);
    else if (!hour) events.push(['0시부터', type]);
    else events.push([hour + '시', type + (previous ? '' : ' 시작')]);
    previous = type;
  }
  if (previous) events.push(['밤까지', '이어짐']);
  return events;
}
