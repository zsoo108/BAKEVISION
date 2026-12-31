import test from 'node:test';
import assert from 'node:assert/strict';
import { applyDuplicateReview } from './duplicateReview.js';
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

const trialPhoto = detections => ({ engine: 'dino_clip', trial: true, detections });
const trialBread = (box, id) => ({ box, detection_id: id, product_id: 2, class_id: 1 });

test('review skips ordinary uploads, unreliable boxes and ambiguous trial IDs', () => {
  const detections = [trialBread([0, 0, 40, 40]), trialBread([0, 0, 10, 10])];
  const trial = trialPhoto(detections);
  for (const other of [null, {}, { ...trial, engine: 'yolo' }, { ...trial, trial: false },
    trialPhoto([detections[0], { ...detections[1], detection_id: '1' }])]) {
    assert.equal(applyDuplicateReview(other), other);
  }
  for (const box of [undefined, [1, 2, 3], [1, 2, NaN, 9], [1, 2, 1, 3], [5, 5, 2, 1]]) {
    const result = applyDuplicateReview(trialPhoto([detections[0], trialBread(box)]));
    assert.deepEqual(result.duplicateReview, { groups: [], singles: [] });
    assert.deepEqual(result.excluded, {});
  }
});

test('a single child at 90% is reversible and requires approval after restoration', () => {
  const catalog = [{ id: 2, class_id: 1, price: 3500 }];
  const parent = trialBread([0, 0, 20, 20], 19);
  const piece = trialBread([11, 0, 21, 10], 41);
  const input = { ...trialPhoto([piece, parent]), approved: { 41: 2 } };
  const result = applyDuplicateReview(input);
  assert.deepEqual(result.duplicateReview, { groups: [], singles: [{ parentId: 19, childId: 41 }] });
  assert.deepEqual(result.detections[0].duplicate, { role: 'single', parentId: 19 });
  assert.equal(result.detections[1], parent);
  assert.deepEqual(visibleDetections(result).map(row => row.id), [19]);
  assert.equal(summarizeDetection(result, catalog).total, 3500);
  const restored = { ...result, excluded: { 41: false } };
  assert.equal(resolvePhotoProducts(restored, catalog), null);
  assert.equal(summarizeDetection(restored, catalog).total, 3500);
  const approved = { ...restored, approved: { 41: 2 } };
  assert.equal(summarizeDetection(approved, catalog).total, 7000);
  assert.equal(applyDuplicateReview(approved), approved);
  assert.equal(input.approved[41], 2);
  assert.equal(input.excluded, undefined);
  assert.equal(piece.duplicate, undefined);
  const below = applyDuplicateReview(trialPhoto([parent, trialBread([11.01, 0, 21.01, 10])]));
  assert.deepEqual(below.duplicateReview.singles, []);
});

test('multiple children leave the entire group visible but unpriced until resolved individually', () => {
  const catalog = [{ id: 2, class_id: 1, price: 3500 }, { id: 9, class_id: 8, price: 3000 }];
  const input = trialPhoto([
    trialBread([0, 0, 20, 20]),
    trialBread([0, 0, 100, 100]),
    { ...trialBread([60, 60, 100, 100]), product_id: 9, class_id: 8 },
    { ...trialBread([110, 0, 140, 30]), needs_review: true, staff_review_required: true },
  ]);
  const result = applyDuplicateReview(input);
  assert.deepEqual(result.duplicateReview, { groups: [{ parentId: 2, childIds: [3, 1] }], singles: [] });
  assert.deepEqual(result.detections.map(d => d.duplicate?.role), ['child', 'parent', 'child', undefined]);
  assert.equal(visibleDetections(result).length, 4);
  assert.equal(summarizeDetection(result, catalog).unresolved, 4);
  assert.equal(summarizeDetection(result, catalog).total, 0);
  const partial = { ...result, excluded: { 2: true }, approved: { 1: 2, 3: 9 } };
  assert.equal(resolvePhotoProducts(partial, catalog), null);
  assert.equal(summarizeDetection(partial, catalog).total, 6500);
  const done = { ...partial, excluded: { 2: true, 4: true } };
  assert.deepEqual(resolvePhotoProducts(done, catalog), [{ product_id: 2, quantity: 1 }, { product_id: 9, quantity: 1 }]);
});

test('ties preserve detector order and a removed box cannot suppress a third box', () => {
  const result = applyDuplicateReview(trialPhoto([
    trialBread([0, 0, 10, 10], 9), trialBread([1, 0, 11, 10], 8), trialBread([2, 0, 12, 10], 7),
  ]));
  assert.deepEqual(result.duplicateReview.singles, [{ parentId: 9, childId: 8 }]);
  assert.deepEqual(visibleDetections(result).map(row => row.id), [9, 7]);
});

const capture = detections => ({engine: 'dino_clip', fromCamera: true, detections});
const catalog = [{id: 2, class_id: 1, price: 3500}, {id: 9, class_id: 8, price: 3000}];

test('a camera classifier disagreement never changes a label or charges a suggested product automatically', () => {
  const camera_alternative = {class_id: 8, product_id: 9, probability: .94};
  const bread = {product_id: 2, class_id: 1, camera_alternative};
  const review = applyDuplicateReview(capture([bread]));
  assert.equal(review.detections[0].classReview, 'advisor');
  assert.equal(review.detections[0].product_id, 2);
  assert.equal(summarizeDetection(review, catalog).total, 0);
  assert.equal(resolvePhotoProducts(review, catalog), null);
  assert.equal(summarizeDetection({...review,approved:{1:2}}, catalog).total, 3500);
  const corrected = {...review,review:{1:9}};
  assert.equal(resolvePhotoProducts(corrected, catalog), null);
  assert.equal(summarizeDetection({...corrected,approved:{1:9}}, catalog).total, 3000);
  const unknown = applyDuplicateReview(capture([{camera_alternative, needs_review:true}]));
  assert.equal(resolvePhotoProducts({...unknown,approved:{1:9}}, catalog),null);
  const trial = applyDuplicateReview(trialPhoto([bread]));
  assert.equal(trial.detections[0].classReview,undefined);
});

test('only changed camera views require approval even at a high margin, with advisor priority', () => {
  const bread = {product_id: 2, class_id: 1, predicted_class: 'croissant', score_gap: .9, camera_view_changed: true};
  const preview = applyDuplicateReview(capture([bread]));
  assert.equal(preview.detections[0].classReview, 'view');
  assert.equal(summarizeDetection(preview, catalog).total, 0);
  assert.equal(resolvePhotoProducts(preview, catalog), null);
  const approved = {...preview, approved: {1: 2}};
  assert.deepEqual(resolvePhotoProducts(approved, catalog), [{product_id: 2, quantity: 1}]);
  assert.equal(applyDuplicateReview(approved), approved);
  assert.equal(resolvePhotoProducts({...approved, review: {1: 9}}, catalog), null);
  const excluded = {...approved, approved: {1: null}, excluded: {1: true}};
  assert.deepEqual(resolvePhotoProducts(excluded, catalog), []);
  assert.equal(resolvePhotoProducts({...excluded, excluded: {1: false}}, catalog), null);
  const alternative = {...bread, camera_alternative: {product_id: 9, class_id: 8}};
  assert.equal(applyDuplicateReview(capture([alternative])).detections[0].classReview, 'advisor');
  assert.equal(applyDuplicateReview(trialPhoto([bread])).detections[0].classReview, undefined);
  const unchanged = capture([{...bread, camera_view_changed: false}]);
  assert.equal(applyDuplicateReview(unchanged), unchanged);
});

test('camera count corrections require independent approval and survive restoration', () => {
  const bread = {product_id: 2, class_id: 1, camera_count_review: true};
  const input = {...capture([bread, bread]), approved: {1: 2}};
  const preview = applyDuplicateReview(input);
  assert.equal(preview.detections[0].countReview, true);
  assert.equal(preview.detections[0].classReview, undefined);
  assert.equal(summarizeDetection(preview, catalog).total, 0);
  const partial = {...preview, approved: {1: 2}, quantities: {1: 2}};
  assert.equal(resolvePhotoProducts(partial, catalog), null);
  const excluded = {...partial, excluded: {2: true}};
  assert.deepEqual(resolvePhotoProducts(excluded, catalog), [{product_id: 2, quantity: 2}]);
  const restored = {...excluded, excluded: {2: false}};
  assert.equal(resolvePhotoProducts(restored, catalog), null);
  const approved = {...restored, approved: {1: 2, 2: 2}};
  assert.equal(applyDuplicateReview(approved), approved);
  assert.equal(summarizeDetection(approved, catalog).total, 10500);
  assert.equal(applyDuplicateReview(trialPhoto([bread])).detections[0].staff_review_required, undefined);
});

test('camera count review preserves suggestions and unresolved product selection', () => {
  const unknown = {camera_count_review: true, needs_review: true, camera_alternative: {product_id: 9, class_id: 8}};
  const result = applyDuplicateReview(capture([unknown]));
  assert.equal(result.detections[0].countReview, true);
  assert.equal(result.detections[0].classReview, 'advisor');
  assert.equal(result.detections[0].camera_alternative, unknown.camera_alternative);
  assert.equal(resolvePhotoProducts({...result, approved: {1: 9}}, catalog), null);
  assert.equal(summarizeDetection({...result, review: {1: 9}, approved: {1: 9}}, catalog).total, 3000);
});

test('a precision capture holds both nested boxes and never discards the smaller bread', () => {
  const input = capture([trialBread([0, 0, 20, 20], 19), trialBread([11, 0, 21, 10], 41)]);
  const result = applyDuplicateReview(input);
  assert.deepEqual(result.duplicateReview.groups, [{parentId: 19, childIds: [41]}]);
  assert.deepEqual(result.excluded, {});
  assert.equal(summarizeDetection(result, catalog).unresolved, 2);
  assert.equal(resolvePhotoProducts({...result, approved: {19: 2}}, catalog), null);
  const done = {...result, approved: {41: 2}, excluded: {19: true}};
  assert.deepEqual(resolvePhotoProducts(done, catalog), [{product_id: 2, quantity: 1}]);
  assert.equal(applyDuplicateReview(done), done);
  assert.equal(input.detections[1].staff_review_required, undefined);
  assert.throws(()=>applyDuplicateReview(capture([input.detections[0], trialBread([0, 0, 2, 2], '19')])), /박스 번호/);
});

test('a nested camera box with an unresolved class still requires explicit product selection', () => {
  const result = applyDuplicateReview(capture([trialBread([0, 0, 20, 20]),
    {...trialBread([0, 0, 10, 10]), needs_review: true}]));
  const approved = {...result, approved: {2: 2}, excluded: {1: true}};
  assert.equal(resolvePhotoProducts(approved, catalog), null);
  assert.equal(resolvePhotoProducts({...approved, review: {2: 9}}, catalog), null);
  assert.equal(summarizeDetection({...approved, review: {2: 9}, approved: {2: 9}}, catalog).total, 3000);
});

test('camera class conflicts hold only ambiguous rows and use the approved catalog price', () => {
  const a = {product_id: 2, class_id: 1, predicted_class: 'a', score_gap: .8};
  const b = {product_id: 9, class_id: 8, predicted_class: 'b', second_class: 'a', score_gap: .3};
  const single = applyDuplicateReview(capture([a, a, {...b, second_class: null}]));
  assert.equal(single.detections[2].classReview, 'single');
  const result = applyDuplicateReview(capture([a, a, b, {...b, score_gap: .6}]));
  assert.deepEqual(result.detections.map(d => d.classReview), [undefined, undefined, 'competing', undefined]);
  assert.equal(summarizeDetection(result, catalog).total, 10000);
  assert.equal(resolvePhotoProducts(result, catalog), null);
  const selected = {...result, review: {3: 2}};
  assert.equal(resolvePhotoProducts({...selected, approved: {3: 9}}, catalog), null);
  assert.equal(summarizeDetection({...selected, approved: {3: 2}}, catalog).total, 13500);
  for (const input of [capture([a, b]), capture([a, {...a, needs_review: true}, b]),
    capture([a, a, {...b, score_gap: null}]), capture([a, a, b, b].map(d=>({...d, second_class: null})))]) {
    assert.equal(applyDuplicateReview(input), input);
  }
});
