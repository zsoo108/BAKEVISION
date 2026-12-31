// Match the device to a nearby Korean forecast point without sending raw coordinates.
export function nearestRegion({latitude, longitude}, stations) {
  if (!Number.isFinite(latitude) || !Number.isFinite(longitude)
      || Math.abs(latitude) > 90 || Math.abs(longitude) > 180) return '';
  const rad = Math.PI / 180;
  let nearest = '';
  let distance = 60; // km. Don't map distant devices to a Korean border town.
  for (const point of stations) {
    const lat = (latitude - point.latitude) * rad;
    const lon = (longitude - point.longitude) * rad;
    const a = Math.sin(lat/2)**2 + Math.cos(latitude*rad)*Math.cos(point.latitude*rad)*Math.sin(lon/2)**2;
    const km = 12742 * Math.asin(Math.sqrt(a));
    if (km < distance) {
      distance = km;
      nearest = point.code;
    }
  }
  return nearest;
}

export function locateForecast(geo, getStations, onRegion) {
  let active = true;
  // Don't hold the forecast page open indefinitely while permission is pending.
  const timer = setTimeout(() => finish(''), 3500);
  function finish(code) {
    clearTimeout(timer);
    if (active) onRegion(code);
  }
  try {
    if (!geo) finish('');
    else geo.getCurrentPosition(async ({coords}) => {
      if (!active) return;
      try {
        const {regions} = await getStations();
        finish(nearestRegion(coords, regions));
      } catch { finish(''); }
    }, () => finish(''), {enableHighAccuracy: false, maximumAge: 300000, timeout: 6000});
  } catch { finish(''); }
  return () => { active = false; clearTimeout(timer); };
}
