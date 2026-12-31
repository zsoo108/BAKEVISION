const CONTAINMENT = 0.9;
// A relative CLIP margin, not a probability. Only use it with evidence from the same tray.
const REVIEW_MARGIN = 0.6;

function cameraConflicts(detections) {
  const counts = new Map();
  for (const d of detections) {
    if (!d?.predicted_class || d.product_id == null || d.needs_review) continue;
    counts.set(d.predicted_class, (counts.get(d.predicted_class) ?? 0) + 1);
  }
  const repeated = [...counts.values()].some(n => n >= 2);
  return d => {
    if (d?.camera_alternative && d.camera_alternative.product_id !== d.product_id) return 'advisor';
    if (d?.camera_view_changed === true) return 'view';
    if (!repeated || !d?.predicted_class || d.product_id == null || d.needs_review ||
        !Number.isFinite(d.score_gap) || d.score_gap >= REVIEW_MARGIN) return;
    if (d.second_class !== d.predicted_class && counts.get(d.second_class) >= 2) return 'competing';
    if (counts.get(d.predicted_class) === 1) return 'single';
  };
}

function contains(parent, child) {
  const [x, y, right, bottom] = parent.box;
  const [a, b, endX, endY] = child.box;
  const width = Math.max(0, Math.min(right, endX) - Math.max(x, a));
  const height = Math.max(0, Math.min(bottom, endY) - Math.max(y, b));
  return width * height / child.area >= CONTAINMENT;
}

// Apply once to a fresh capture or opt-in trial. Never recompute a saved staff decision.
export function applyDuplicateReview(preview) {
  const camera = preview?.fromCamera === true;
  if (preview?.engine !== 'dino_clip' || (!camera && preview.trial !== true) || preview.duplicateReview ||
      !Array.isArray(preview.detections)) return preview;

  const candidates = [];
  const seen = new Set();
  for (const [index, detection] of preview.detections.entries()) {
    const id = detection?.detection_id ?? index + 1;
    // Approval and exclusion maps use string keys, including for numeric IDs.
    const key = String(id);
    if ((!Number.isSafeInteger(id) && typeof id !== 'string') || !key.trim() ||
        key in Object.prototype || seen.has(key)) {
      if (camera) throw new Error('인식 박스 번호를 구분할 수 없습니다. 다시 촬영하세요.');
      return preview;
    }
    seen.add(key);
    const box = detection?.box;
    if (preview.excluded?.[id] || !Array.isArray(box) || box.length !== 4 || !box.every(Number.isFinite)) continue;
    const [x, y, right, bottom] = box;
    const area = (right - x) * (bottom - y);
    if (x < 0 || y < 0 || x >= right || y >= bottom || !Number.isFinite(area) || !area) continue;
    candidates.push({ id, box, area });
  }

  // Stable sorting keeps detector order on ties. A suppressed box cannot own another box.
  const kept = [];
  const children = new Map();
  for (const candidate of candidates.sort((a, b) => b.area - a.area)) {
    const parent = kept.find(other => contains(other, candidate));
    if (!parent) {
      kept.push(candidate);
      continue;
    }
    if (!children.has(parent.id)) children.set(parent.id, []);
    children.get(parent.id).push(candidate.id);
  }

  const groups = [], singles = [];
  const roles = new Map();
  const excluded = { ...preview.excluded };
  for (const [parentId, childIds] of children) {
    // A close-up can contain two distinct breads. Camera captures never drop either box.
    if (!camera && childIds.length === 1) {
      const [childId] = childIds;
      singles.push({ parentId, childId });
      excluded[childId] = true;
      roles.set(childId, { role: 'single', parentId });
    } else {
      groups.push({ parentId, childIds });
      roles.set(parentId, { role: 'parent', parentId });
      for (const id of childIds) roles.set(id, { role: 'child', parentId });
    }
  }

  const approved = { ...preview.approved };
  const conflict = camera && cameraConflicts(preview.detections);
  const detections = preview.detections.map((detection, index) => {
    const id = detection?.detection_id ?? index + 1;
    const duplicate = roles.get(id);
    const classReview = camera && conflict(detection);
    const countReview = camera && detection?.camera_count_review === true;
    if (!duplicate && !classReview && !countReview) return detection;
    delete approved[id];
    return { ...detection, ...(duplicate && { duplicate }), ...(classReview && { classReview }),
      ...(countReview && { countReview }), staff_review_required: true };
  });
  if (camera && !groups.length && !detections.some(d => d.classReview || d.countReview)) return preview;
  return { ...preview, detections, approved, excluded, duplicateReview: { groups, singles } };
}
