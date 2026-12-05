/*
 * AdaptiveUI - offline evaluation with simulated users.
 * Run:  node sim/simulate.js
 *
 * Four synthetic personas generate ~300 tool selections each (20 workdays).
 * For every selection we ask each predictor for its top-3 suggestions
 * *before* revealing the true choice, then score top-3 hit rate and
 * mean reciprocal rank (MRR). A seeded RNG makes results reproducible.
 */
'use strict';
const fs = require('fs');
const path = require('path');
const { UserModel } = require('../js/adaptive-engine.js');

const ITEMS = ['email', 'calendar', 'tasks', 'notes', 'files', 'chat',
  'reports', 'analytics', 'search', 'learning', 'settings', 'help'];

function mulberry32(seed) {
  return function () {
    seed |= 0; seed = (seed + 0x6D2B79F5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const pick = (arr, rng) => arr[Math.floor(rng() * arr.length)];

// ---- personas -------------------------------------------------------------
function routinePersona(rng, days, routines, noise) {
  const events = [];
  for (let d = 0; d < days; d++) {
    routines.forEach(({ hour, seq }) => {
      seq.forEach((id, i) => {
        const when = new Date(2026, 10, 2 + d, hour, i * 4);
        events.push({ id: rng() < noise ? pick(ITEMS, rng) : id, when });
      });
    });
  }
  return events;
}

const PERSONAS = {
  'Routine analyst (fixed sequences)': (rng) => routinePersona(rng, 20, [
    { hour: 8, seq: ['email', 'calendar', 'tasks', 'chat'] },
    { hour: 13, seq: ['reports', 'analytics', 'files', 'reports'] },
    { hour: 17, seq: ['notes', 'learning'] },
  ], 0.15),

  'Context worker (time-of-day, random order)': (rng) => {
    const slots = [
      { hour: 9, pool: ['email', 'calendar', 'chat'] },
      { hour: 14, pool: ['reports', 'analytics', 'files'] },
      { hour: 19, pool: ['learning', 'notes', 'search'] },
    ];
    const ev = [];
    for (let d = 0; d < 20; d++) {
      slots.forEach(({ hour, pool }) => {
        for (let i = 0; i < 5; i++) {
          ev.push({ id: rng() < 0.15 ? pick(ITEMS, rng) : pick(pool, rng), when: new Date(2026, 10, 2 + d, hour, i * 5) });
        }
      });
    }
    return ev;
  },

  'Explorer (popularity only, Zipf)': (rng) => {
    const order = ['search', 'files', 'chat', 'email', 'notes', 'reports', 'tasks', 'analytics', 'calendar', 'learning', 'help', 'settings'];
    const w = order.map((_, i) => 1 / (i + 1));
    const tot = w.reduce((a, b) => a + b, 0);
    const ev = [];
    for (let n = 0; n < 300; n++) {
      let r = rng() * tot, k = 0;
      while (r > w[k]) { r -= w[k]; k++; }
      ev.push({ id: order[k], when: new Date(2026, 10, 2 + Math.floor(n / 15), 8 + Math.floor(rng() * 12), 0) });
    }
    return ev;
  },

  'Role change (concept drift at midpoint)': (rng) => {
    const a = routinePersona(rng, 10, [
      { hour: 9, seq: ['email', 'calendar', 'tasks'] },
      { hour: 14, seq: ['notes', 'files', 'chat'] },
      { hour: 18, seq: ['learning', 'search', 'notes'] },
    ], 0.1);
    const b = routinePersona(rng, 10, [
      { hour: 9, seq: ['analytics', 'reports', 'chat'] },
      { hour: 14, seq: ['help', 'settings', 'files'] },
      { hour: 18, seq: ['search', 'analytics', 'reports'] },
    ], 0.1).map((e) => ({ id: e.id, when: new Date(e.when.getTime() + 10 * 86400000) }));
    return a.concat(b);
  },
};

// ---- predictors -------------------------------------------------------------
function evaluate(events, makeModel) {
  const m = makeModel();
  events.forEach((e) => m.observe(e.id, e.when));
  return m;
}
function staticBaseline(events) {
  // a non-adaptive "favorites" row: always the first three catalogue items
  const fixed = ITEMS.slice(0, 3);
  let top3 = 0, rr = 0;
  events.slice(1).forEach((e) => {
    const rank = ITEMS.indexOf(e.id) + 1;
    if (fixed.indexOf(e.id) !== -1) top3++;
    rr += 1 / rank;
  });
  const n = events.length - 1;
  return { top3: top3 / n, mrr: rr / n };
}

const PREDICTORS = {
  'Static (no adaptation)': null,
  'Frequency only': () => new UserModel(ITEMS, { experts: ['frequency'] }),
  'Sequence only (Markov)': () => new UserModel(ITEMS, { experts: ['sequence'] }),
  'Time-of-day only': () => new UserModel(ITEMS, { experts: ['context'] }),
  'AdaptiveUI ensemble': () => new UserModel(ITEMS),
};

const results = [];
Object.entries(PERSONAS).forEach(([persona, gen], pi) => {
  const events = gen(mulberry32(1000 + pi));
  const row = { persona, n: events.length, scores: {}, weights: null };
  Object.entries(PREDICTORS).forEach(([name, make]) => {
    if (!make) { row.scores[name] = staticBaseline(events); return; }
    const m = evaluate(events, make);
    const met = m.metrics();
    row.scores[name] = { top3: met.top3, mrr: met.mrr };
    if (name === 'AdaptiveUI ensemble') row.weights = m.weights;
  });
  results.push(row);
});

// ---- report -------------------------------------------------------------
const names = Object.keys(PREDICTORS);
const pct = (x) => (x * 100).toFixed(1) + '%';
let md = '# Simulation results (top-3 hit rate / MRR)\n\n';
md += '| Persona | n | ' + names.join(' | ') + ' |\n|' + '---|'.repeat(names.length + 2) + '\n';
results.forEach((r) => {
  md += '| ' + r.persona + ' | ' + r.n + ' | ' +
    names.map((k) => pct(r.scores[k].top3) + ' / ' + r.scores[k].mrr.toFixed(2)).join(' | ') + ' |\n';
});
const avg = (k, f) => results.reduce((s, r) => s + r.scores[k][f], 0) / results.length;
md += '| **Average** | | ' + names.map((k) => '**' + pct(avg(k, 'top3')) + ' / ' + avg(k, 'mrr').toFixed(2) + '**').join(' | ') + ' |\n\n';
md += '## Learned ensemble weights (end of run)\n\n| Persona | Frequency | Sequence | Time of day |\n|---|---|---|---|\n';
results.forEach((r) => {
  md += '| ' + r.persona + ' | ' + pct(r.weights.frequency) + ' | ' + pct(r.weights.sequence) + ' | ' + pct(r.weights.context) + ' |\n';
});

const outDir = path.join(__dirname, '..', 'results');
fs.mkdirSync(outDir, { recursive: true });
fs.writeFileSync(path.join(outDir, 'simulation-results.md'), md);
fs.writeFileSync(path.join(outDir, 'simulation-results.json'), JSON.stringify(results, null, 2));
console.log(md);
