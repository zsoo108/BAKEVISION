export function placePhotoLabels(detections, width, height) {
  if (!(width > 0 && height > 0) || !detections.length) return [];

  const digits = Math.max(...detections.map((d, i) => String(d.detection_id ?? i + 1).length));
  const aspect = Math.max(1.2, 0.7 + digits * 0.5);
  const size = Math.min(width / (aspect + 0.4), Math.min(width, height) / 16);
  const gap = size * 0.2;
  const badgeWidth = size * aspect;
  const slots = [];

  const rowStep = Math.max(size + gap, height / 64);
  const columnStep = Math.max(badgeWidth + gap, width / 64);
  for (let y = gap; y + size <= height - gap; y += rowStep) {
    for (let x = gap; x + badgeWidth <= width - gap; x += columnStep) {
      slots.push({ x, y });
    }
  }

  return detections.map(({ box: [x1, y1, x2, y2] }) => {
    let closest = -1;
    let distance = Infinity;
    for (const [index, { x, y }] of slots.entries()) {
      const next = (x - x1) ** 2 + (y - y1) ** 2;
      if (next < distance) {
        closest = index;
        distance = next;
      }
    }
    if (closest === -1) return null;

    const [{ x, y }] = slots.splice(closest, 1);
    const centerX = x + badgeWidth / 2;
    const centerY = y + size / 2;
    return {
      x, y, width: badgeWidth, height: size, centerX, centerY,
      anchorX: Math.max(x1, Math.min(centerX, x2)),
      anchorY: Math.max(y1, Math.min(centerY, y2)),
    };
  });
}
