/* Unit tests for adaptive-engine.js.  Run: node tests/engine.test.js */
'use strict';
const assert = require('assert');
const { UserModel, ExpertiseModel, MotorModel, ThompsonSampler, contextBucket, _sampleBeta } = require('../js/adaptive-engine.js');

let passed = 0;
function test(name, fn) {
  try { fn(); passed++; console.log('  ok   ' + name); }
  catch (e) { console.error('  FAIL ' + name + '\n       ' + e.message); process.exitCode = 1; }
}
const ITEMS = ['a', 'b', 'c', 'd', 'e'];
const at = (h) => new Date(2026, 10, 2, h, 0);

console.log('UserModel');
test('cold start keeps catalogue order (stable ties)', () => {
  const m = new UserModel(ITEMS);
  assert.deepStrictEqual(m.predict(3, at(9)).map((p) => p.id), ['a', 'b', 'c']);
});
test('frequency: most-used item ranks first', () => {
  const m = new UserModel(ITEMS, { experts: ['frequency'] });
  for (let i = 0; i < 5; i++) m.observe('d', at(9));
  m.observe('b', at(9));
  assert.strictEqual(m.predict(1, at(9))[0].id, 'd');
});
test('sequence: learns a -> c transition', () => {
  const m = new UserModel(ITEMS, { experts: ['sequence'] });
  for (let i = 0; i < 6; i++) { m.observe('a', at(9)); m.observe('c', at(9)); m.observe('e', at(9)); }
  m.observe('a', at(9));
  assert.strictEqual(m.predict(1, at(9))[0].id, 'c');
});
test('context: morning and evening predictions differ', () => {
  const m = new UserModel(ITEMS, { experts: ['context'] });
  for (let i = 0; i < 6; i++) { m.observe('b', at(8)); m.observe('e', at(20)); }
  assert.strictEqual(m.predict(1, at(9))[0].id, 'b');
  assert.strictEqual(m.predict(1, at(21))[0].id, 'e');
});
test('ensemble weights stay a probability distribution', () => {
  const m = new UserModel(ITEMS);
  for (let i = 0; i < 50; i++) m.observe(ITEMS[i % 5], at(i % 24));
  const s = Object.values(m.weights).reduce((x, y) => x + y, 0);
  assert.ok(Math.abs(s - 1) < 1e-9);
  Object.values(m.weights).forEach((w) => assert.ok(w > 0));
});
test('ensemble shifts weight to the sequence expert for a strict cycle', () => {
  const m = new UserModel(ITEMS);
  for (let i = 0; i < 100; i++) m.observe(ITEMS[i % 5], at(10));
  assert.ok(m.weights.sequence > 0.8, 'sequence weight ' + m.weights.sequence);
});
test('metrics count predictions and hits', () => {
  const m = new UserModel(ITEMS, { experts: ['frequency'] });
  for (let i = 0; i < 10; i++) m.observe('a', at(9));
  const met = m.metrics();
  assert.strictEqual(met.predictions, 9);
  assert.strictEqual(met.top1, 1);
});
test('explain() returns a readable reason', () => {
  const m = new UserModel(ITEMS);
  for (let i = 0; i < 5; i++) m.observe('c', at(9));
  assert.match(m.explain('c', at(9)), /^Suggested because/);
});
test('serialization round-trip preserves predictions', () => {
  const m = new UserModel(ITEMS);
  ['a', 'b', 'c', 'a', 'b', 'c', 'a'].forEach((x) => m.observe(x, at(9)));
  const m2 = new UserModel(ITEMS).load(JSON.parse(JSON.stringify(m.toJSON())));
  assert.deepStrictEqual(m2.predict(3, at(9)), m.predict(3, at(9)));
});
test('unknown ids are ignored', () => {
  const m = new UserModel(ITEMS);
  m.observe('zzz', at(9));
  assert.strictEqual(m.t, 0);
});

console.log('ExpertiseModel');
test('stays novice until enough samples', () => {
  const x = new ExpertiseModel();
  for (let i = 0; i < 3; i++) x.recordSelection(500, true);
  assert.strictEqual(x.level(), 'novice');
});
test('fast selections with shortcuts reach expert', () => {
  const x = new ExpertiseModel();
  for (let i = 0; i < 30; i++) x.recordSelection(800, i % 2 === 0);
  assert.strictEqual(x.level(), 'expert');
});
test('slow selections with help requests stay novice', () => {
  const x = new ExpertiseModel();
  for (let i = 0; i < 10; i++) { x.recordSelection(6000); x.recordHelp(); }
  assert.strictEqual(x.level(), 'novice');
});

console.log('MotorModel');
test('no scaling with clean clicks', () => {
  const mm = new MotorModel();
  for (let i = 0; i < 10; i++) mm.recordHit();
  assert.strictEqual(mm.recommendedScale(), 1);
});
test('frequent near misses enlarge targets', () => {
  const mm = new MotorModel();
  for (let i = 0; i < 6; i++) mm.recordHit();
  for (let i = 0; i < 4; i++) mm.recordNearMiss();
  assert.strictEqual(mm.recommendedScale(), 1.5);
});

console.log('ThompsonSampler');
test('beta sampler mean is close to a/(a+b)', () => {
  let s = 0; const n = 4000;
  for (let i = 0; i < n; i++) s += _sampleBeta(3, 7, Math.random);
  assert.ok(Math.abs(s / n - 0.3) < 0.03, 'mean ' + s / n);
});
test('bandit converges to the better arm', () => {
  const b = new ThompsonSampler(['x', 'y']);
  const p = { x: 0.2, y: 0.7 };
  let yPulls = 0;
  for (let i = 0; i < 500; i++) {
    const arm = b.choose();
    if (i >= 400 && arm === 'y') yPulls++;
    b.update(arm, Math.random() < p[arm]);
  }
  assert.ok(yPulls > 80, 'y chosen ' + yPulls + '/100 in last 100 rounds');
});

console.log('helpers');
test('contextBucket maps hours to 4 buckets', () => {
  assert.deepStrictEqual([2, 8, 14, 20].map((h) => contextBucket(at(h))), [0, 1, 2, 3]);
});

console.log('\n' + passed + ' tests passed' + (process.exitCode ? ' (with failures)' : ''));
