import test from 'node:test';
import assert from 'node:assert/strict';
import { addCartItems, confirmDetection, changeQuantity, needsYoloReview, parseQuantity, reconcilePhotoCart, replaceCartProduct, resolvePhotoProducts, summarizeDetection, visibleDetections } from './cart.js';

test('only low-confidence YOLO candidates require explicit review without changing cart aggregation', () => {
  const product = { id: 3, class_id: 2, name: 'bread', price: 2500 };
  const low = { detection_id: 1, product_id: 3, class_id: 2, confidence: 0.49 };
  const high = { ...low, detection_id: 2, confidence: 0.50 };
  const preview = { engine: 'yolo', detections: [low, high] };
  assert.equal(needsYoloReview(preview, low, 1, product), true);
  assert.equal(needsYoloReview(preview, high, 2, product), false);
  assert.equal(needsYoloReview({ ...preview, engine: 'dino_clip' }, low, 1, product), false);
  assert.equal(needsYoloReview({ ...preview, verified: { 1: 3 } }, low, 1, product), false);
  assert.equal(needsYoloReview({ ...preview, verified: { 1: 3 } }, low, 1, { id: 4 }), true);
  assert.deepEqual(resolvePhotoProducts(preview, [product]), [{ product_id: 3, quantity: 2 }]);
});
test('frames and repeated confirmations cannot accumulate or overwrite manual edits', () => {
  const frame = [{ product_id: 1, quantity: 2 }];
  const cart = confirmDetection(frame, false);
  frame[0].quantity = 8;
  assert.equal(cart[0].quantity, 2);
  const edited = changeQuantity(cart, 1, 4);
  assert.equal(confirmDetection(frame, true), null);
  assert.equal(edited[0].quantity, 4);
  assert.deepEqual(changeQuantity(edited, 1, 0), edited);
});

const products = [{ id: 2, class_id: 1 }, { id: 9, class_id: 8 }];

test('cart replacement merges an existing product by ID and preserves unrelated rows', () => {
  const cart = [{product_id: 2, quantity: 3}, {product_id: 9, quantity: 2}];
  const catalog = [...products, {id: 3}];
  const other = {product_id: 3, quantity: 1};
  assert.deepEqual(replaceCartProduct([...cart, other], 2, 9, catalog), [{product_id: 9, quantity: 5}, other]);
  assert.equal(replaceCartProduct(cart, 2, 10, catalog), cart);
  assert.deepEqual(replaceCartProduct(cart, 2, 3, catalog), [{product_id: 3, quantity: 3}, cart[1]]);
  const full = [cart[0], {...cart[1], quantity: 98}];
  assert.equal(replaceCartProduct(full, 2, 9, catalog), full);
});

test('manual additions merge with recognized items and reject oversized updates atomically', () => {
  const cart = [{product_id: 9, quantity: 6}, {product_id: 2, quantity: 3}];
  assert.deepEqual(addCartItems(cart, [
    {product_id: 9, quantity: 2}, {product_id: 20, quantity: 1}, {product_id: 20, quantity: 2},
  ]), [{product_id: 9, quantity: 8}, cart[1], {product_id: 20, quantity: 3}]);
  assert.equal(addCartItems(cart, [{product_id: 20, quantity: 1}, {product_id: 9, quantity: 94}]), cart);
  assert.equal(cart[0].quantity, 6);
});

test('cleared and invalid quantity drafts cannot become a payable quantity', () => {
  for (const input of ['', '0', '-1', '1.5', '1e1', '100', ' ']) assert.equal(parseQuantity(input), null);
  for (const quantity of [1, 6, 99]) assert.equal(parseQuantity(String(quantity)), quantity);
});

test('photo corrections reconcile one batch without re-adding it or removing unrelated products', () => {
  const previous = [{ product_id: 9, quantity: 6 }, { product_id: 2, quantity: 3 }];
  const manual = [{ product_id: 9, quantity: 2 }, { product_id: 20, quantity: 1 }];
  const cart = reconcilePhotoCart(manual, [], previous);
  assert.equal(reconcilePhotoCart(cart, previous, previous), cart);
  const next = [{ product_id: 9, quantity: 5 }, { product_id: 2, quantity: 4 }];
  assert.deepEqual(reconcilePhotoCart(cart, previous, next), [
    { product_id: 9, quantity: 7 }, manual[1], { product_id: 2, quantity: 4 },
  ]);
  assert.deepEqual(reconcilePhotoCart(cart, previous, []), manual);
  assert.equal(reconcilePhotoCart([{ product_id: 9, quantity: 97 }], [], previous), null);
});
test('reviewed quantities use the selected product price without modifying detections', () => {
  const catalog = [{id: 2, class_id: 1, price: 3500}, {id: 9, class_id: 8, price: 3000}];
  const detections = [{product_id: 2, class_id: 1}];
  const preview = {detections, review: {1: 9}, quantities: {1: 3}};
  assert.equal(summarizeDetection(preview, catalog).total, 9000);
  assert.deepEqual(resolvePhotoProducts(preview, catalog), [{product_id: 9, quantity: 3}]);
  assert.equal(resolvePhotoProducts({...preview, quantities: {1: 1.5}}, catalog), null);
  assert.equal(detections[0].product_id, 2);
});

test('recognized items are priced automatically while uncertain boxes remain unpriced', () => {
  const catalog = [{ id: 2, class_id: 1, name: 'croissant', price: 3500 }, { id: 9, class_id: 8, name: 'muffin', price: 3000 }];
  const detections = [
    { product_id: 2, class_id: 1 },
    { product_id: 2, class_id: 1 },
    { product_id: 9, class_id: 8, needs_review: true },
  ];
  assert.deepEqual(summarizeDetection({ detections }, catalog), {
    items: [{ product_id: 2, name: 'croissant', price: 3500, quantity: 2, subtotal: 7000 }],
    unresolved: 1,
    total: 7000,
  });
  assert.equal(resolvePhotoProducts({ detections }, catalog), null);
  assert.equal(summarizeDetection({ detections, review: { 3: 9 } }, catalog).total, 10000);
  assert.deepEqual(resolvePhotoProducts({ detections, review: { 3: 9 } }, catalog), [
    { product_id: 2, quantity: 2 }, { product_id: 9, quantity: 1 },
  ]);
});

test('photo confirmation requires a choice for ambiguous or mismatched boxes', () => {
  const detections = [
    { detection_id: 'a', product_id: 2, class_id: 1, needs_review: true },
    { detection_id: 'b', product_id: 2, class_id: 8 },
  ];
  assert.equal(resolvePhotoProducts({ detections }, products), null);
  assert.equal(resolvePhotoProducts({ detections, review: { a: 9 } }, products), null);
  const preview = { detections, review: { a: 9, b: 9 } };
  assert.deepEqual(confirmDetection(resolvePhotoProducts(preview, products), false), [{ product_id: 9, quantity: 2 }]);
  assert.equal(detections[0].product_id, 2);
});

test('a different fixed webcam frame can be confirmed after the previous one', () => {
  const detections = [{ product_id: 2, class_id: 1 }];
  const first = { detections, confirmed: true };
  const next = { detections, review: { 1: 9 } };
  assert.equal(confirmDetection(resolvePhotoProducts(first, products), first.confirmed), null);
  assert.deepEqual(confirmDetection(resolvePhotoProducts(next, products), next.confirmed), [{ product_id: 9, quantity: 1 }]);
});

test('review replaces a misclassified box, excludes an uncertain box, and prices manually added units', () => {
  const catalog = [
    { id: 2, class_id: 1, name: 'croissant', price: 3500 },
    { id: 9, class_id: 8, name: 'muffin', price: 3000 },
  ];
  const detections = [
    { product_id: 9, class_id: 8 },
    { product_id: 2, class_id: 1, needs_review: true },
    { product_id: 2, class_id: 1 },
  ];
  const draft = { detections, excluded: { 2: true }, review: { 1: 2 },
    manualItems: [{ product_id: 2, quantity: 2 }, { product_id: 9, quantity: 1 }] };
  assert.deepEqual(visibleDetections(draft).map(({ id }) => id), [1, 3]);
  assert.equal(summarizeDetection(draft, catalog).total, 17000);
  assert.deepEqual(resolvePhotoProducts(draft, catalog), [
    { product_id: 2, quantity: 4 }, { product_id: 9, quantity: 1 },
  ]);
  assert.equal(resolvePhotoProducts({ ...draft, excluded: {} }, catalog), null);
  assert.equal(resolvePhotoProducts({ ...draft, manualItems: [{ product_id: 2, quantity: 98 }] }, catalog), null);
  assert.equal(detections[0].product_id, 9);
});

test('manual items can be confirmed after an empty analysis', () => {
  const manualItems = [{ product_id: 2, quantity: 3 }];
  assert.deepEqual(resolvePhotoProducts({ detections: [], manualItems }, products), manualItems);
});

test('trial candidates stay visible and unpriced until staff approve the selected product', () => {
  const catalog = [{ id: 2, class_id: 1, price: 3500 }, { id: 9, class_id: 8, price: 3000 }];
  const detections = [
    { detection_id: 1, product_id: 2, class_id: 1 },
    { detection_id: 2, product_id: 2, class_id: 1, needs_review: true, staff_review_required: true },
    { detection_id: 3, product_id: 2, class_id: 1, needs_review: true, staff_review_required: true },
  ];
  const preview = { detections, trial: true };
  assert.equal(visibleDetections(preview).length, 3);
  assert.equal(summarizeDetection(preview, catalog).total, 3500);
  assert.equal(resolvePhotoProducts(preview, catalog), null);
  const corrected = { ...preview, review: { 2: 9 }, excluded: { 3: true } };
  assert.equal(resolvePhotoProducts({ ...corrected, approved: { 2: 2 } }, catalog), null);
  const approved = { ...corrected, approved: { 2: 9, 3: 2 } };
  const items = resolvePhotoProducts(approved, catalog);
  assert.deepEqual(confirmDetection(items, false), [{ product_id: 2, quantity: 1 }, { product_id: 9, quantity: 1 }]);
  assert.equal(summarizeDetection(approved, catalog).total, 6500);
  assert.equal(confirmDetection(items, true), null);
});
