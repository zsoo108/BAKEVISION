// Confirmation replaces the cart once per analysis. Frames never mutate the cart.
export function confirmDetection(items, alreadyConfirmed) {
  if (alreadyConfirmed) return null;
  return items.map(({ product_id, quantity }) => ({ product_id, quantity: Math.min(99, quantity) }));
}
export function changeQuantity(items, id, value) {
  if (!Number.isInteger(value) || value < 1 || value > 99) return items;
  return items.map(x => x.product_id === id && x.quantity !== value ? { ...x, quantity: value } : x);
}

export function parseQuantity(input) {
  const value = Number(input);
  return /^\d+$/.test(input) && value >= 1 && value <= 99 ? value : null;
}

export function addCartItems(items, additions) {
  const rows = new Map(items.map(item => [item.product_id, item]));
  for (const { product_id, quantity } of additions) {
    const total = (rows.get(product_id)?.quantity ?? 0) + quantity;
    if (!Number.isInteger(quantity) || quantity < 1 || total > 99) return items;
    rows.set(product_id, { product_id, quantity: total });
  }
  return [...rows.values()];
}

// Apply only the changes in the photographed tray, leaving unrelated sale rows alone.
export function reconcilePhotoCart(cart, previous, next) {
  const difference = new Map(previous.map(item => [item.product_id, -item.quantity]));
  for (const { product_id, quantity } of next) {
    difference.set(product_id, (difference.get(product_id) ?? 0) + quantity);
  }
  const rows = new Map(cart.map(item => [item.product_id, item]));
  let changed = false;
  for (const [product_id, delta] of difference) {
    if (!delta) continue;
    const before = rows.get(product_id)?.quantity ?? 0;
    const quantity = Math.max(0, before + delta);
    if (quantity > 99) return null;
    if (quantity === before) continue;
    changed = true;
    if (quantity) rows.set(product_id, { product_id, quantity });
    else rows.delete(product_id);
  }
  return changed ? [...rows.values()] : cart;
}

export function replaceCartProduct(items, id, replacement, products) {
  const source = items.find(item => item.product_id === id);
  if (!source || id === replacement || !products.some(product => product.id === replacement)) return items;
  if (items.some(item => item.product_id === replacement)) {
    const merged = addCartItems(items, [{ product_id: replacement, quantity: source.quantity }]);
    return merged === items ? items : merged.filter(item => item.product_id !== id);
  }
  return items.map(item => item.product_id === id ? {...item, product_id: replacement} : item);
}

export function reviewProduct(preview,detection,id,products) {
  const override=preview.review?.[id];
  if(override != null)return products.find(product=>product.id===override);
  // A duplicate flag must not turn an unresolved camera classification into an approvable guess.
  if(detection.needs_review && (preview.fromCamera || !detection.staff_review_required))return;
  return products.find(product=>product.id===detection.product_id && product.class_id===detection.class_id);
}

export function needsStaffApproval(preview, detection, id, product) {
  return detection.staff_review_required === true &&
    (!product || preview.approved?.[id] !== product.id);
}

export const YOLO_REVIEW_CONFIDENCE = 0.5;

export function needsYoloReview(preview, detection, id, product) {
  return (!preview?.engine || preview.engine === 'yolo') &&
    !!product && Number.isFinite(detection.confidence) && detection.confidence < YOLO_REVIEW_CONFIDENCE &&
    preview?.verified?.[id] !== product.id;
}

export function resolvePhotoProducts(preview, products) {
  if (!preview) return null;
  const {items, unresolved} = summarizeDetection(preview, products);
  if (unresolved || items.some(item=>item.quantity>99)) return null;
  return items.map(({product_id,quantity})=>({product_id,quantity}));
}

export function visibleDetections(preview) {
  return (preview?.detections ?? []).map((detection, index) => ({
    detection,
    id: detection.detection_id ?? index + 1,
  })).filter(({ id }) => !preview.excluded?.[id]);
}

export function summarizeDetection(preview, products) {
  const counts = new Map();
  let unresolved=0;
  function addProduct(product, quantity) {
    const item = counts.get(product.id) ?? {
      product_id: product.id, name: product.name, price: product.price, quantity: 0,
    };
    item.quantity += quantity;
    counts.set(product.id, item);
  }
  for (const { detection, id } of visibleDetections(preview)) {
    const product = reviewProduct(preview, detection, id, products);
    if (!product || needsStaffApproval(preview, detection, id, product)) {
      unresolved++;
      continue;
    }
    const quantity = preview.quantities?.[id] ?? 1;
    if (!Number.isInteger(quantity) || quantity < 1 || quantity > 99) {
      unresolved++;
      continue;
    }
    addProduct(product, quantity);
  }
  for (const { product_id, quantity } of preview?.manualItems ?? []) {
    const product = products.find(item => item.id === product_id);
    if (!product || !Number.isInteger(quantity) || quantity < 1) {
      unresolved++;
      continue;
    }
    addProduct(product, quantity);
  }
  const items=[...counts.values()].map(item=>({...item,subtotal:item.quantity*item.price}));
  return {items,unresolved,total:items.reduce((sum,item)=>sum+item.subtotal,0)};
}
