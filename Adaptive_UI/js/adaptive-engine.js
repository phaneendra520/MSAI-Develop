/*
 * AdaptiveUI - adaptive-engine.js
 * ---------------------------------------------------------------
 * The "intelligence" behind the adaptive user interface. It contains
 * four small, explainable models that learn from the user's
 * interactions at runtime:
 *
 *   1. UserModel         - predicts the next tool the user will open.
 *                          An online ensemble of three "experts":
 *                            a) recency-weighted frequency
 *                            b) first-order Markov chain (sequence)
 *                            c) time-of-day context (naive Bayes style)
 *                          Expert weights are learned online with the
 *                          Hedge / Bayesian mixture update, so the
 *                          model discovers which signal fits each user.
 *   2. ExpertiseModel    - estimates novice / intermediate / expert
 *                          from selection time, help use and shortcuts.
 *   3. MotorModel        - detects "near-miss" clicks and recommends a
 *                          larger target scale (ability-based adaptation).
 *   4. ThompsonSampler   - a two-armed Bernoulli bandit that learns which
 *                          suggestion presentation the user benefits from.
 *
 * The file is written as a UMD module so the same code runs in the
 * browser (window.AdaptiveEngine) and in Node.js (tests, simulation).
 *
 * Author: Phaneendra Yerra (MSAI-631)
 * License: MIT
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    root.AdaptiveEngine = factory();
  }
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  const CONTEXT_LABELS = ['night', 'morning', 'afternoon', 'evening'];

  /** Map a Date to one of four 6-hour context buckets. */
  function contextBucket(date) {
    const h = (date instanceof Date ? date : new Date(date)).getHours();
    return Math.floor(h / 6); // 0 night, 1 morning, 2 afternoon, 3 evening
  }

  function normalize(obj) {
    let sum = 0;
    for (const k in obj) sum += obj[k];
    const out = {};
    for (const k in obj) out[k] = sum > 0 ? obj[k] / sum : 0;
    return out;
  }

  /* ============================================================= *
   * 1. UserModel: next-action prediction (online ensemble)
   * ============================================================= */
  class UserModel {
    /**
     * @param {string[]} items  ids of every selectable tool
     * @param {object}   opts   halfLife (interactions), eta (learning rate), alpha (smoothing)
     */
    constructor(items, opts = {}) {
      this.items = items.slice();
      this.halfLife = opts.halfLife != null ? opts.halfLife : 25;
      this.eta = opts.eta != null ? opts.eta : 0.5;
      this.alpha = opts.alpha != null ? opts.alpha : 0.5;
      this.experts = opts.experts || ['frequency', 'sequence', 'context'];
      this.reset();
    }

    reset() {
      this.t = 0;
      this.freq = {};
      this.trans = {};
      this.ctx = [{}, {}, {}, {}];
      this.ctxTotals = [0, 0, 0, 0];
      this.last = null;
      this.weights = {};
      this.experts.forEach((e) => (this.weights[e] = 1 / this.experts.length));
      this.stats = { predictions: 0, top1: 0, top3: 0, rrSum: 0 };
    }

    /** Probability distribution over items from each expert. */
    expertDistributions(date) {
      const N = this.items.length;
      const a = this.alpha;
      const dists = {};

      // a) recency-weighted frequency (exponential decay)
      let fSum = 0;
      this.items.forEach((id) => (fSum += this.freq[id] || 0));
      dists.frequency = {};
      this.items.forEach((id) => {
        dists.frequency[id] = ((this.freq[id] || 0) + a) / (fSum + a * N);
      });

      // b) first-order Markov chain P(next | last)
      const row = (this.last && this.trans[this.last]) || {};
      let rSum = 0;
      for (const k in row) rSum += row[k];
      dists.sequence = {};
      this.items.forEach((id) => {
        dists.sequence[id] = ((row[id] || 0) + a) / (rSum + a * N);
      });

      // c) time-of-day context P(item | bucket)
      const b = contextBucket(date);
      const c = this.ctx[b];
      dists.context = {};
      this.items.forEach((id) => {
        dists.context[id] = ((c[id] || 0) + a) / (this.ctxTotals[b] + a * N);
      });

      return dists;
    }

    /** Ensemble score for every item: sum_e w_e * P_e(item). */
    scores(date = new Date()) {
      const dists = this.expertDistributions(date);
      const out = {};
      this.items.forEach((id) => {
        let s = 0;
        const parts = {};
        this.experts.forEach((e) => {
          parts[e] = this.weights[e] * dists[e][id];
          s += parts[e];
        });
        out[id] = { id, score: s, parts };
      });
      return out;
    }

    /** Top-k predicted items, highest score first. Ties keep catalogue order (stability). */
    predict(k = 3, date = new Date(), exclude = []) {
      const sc = this.scores(date);
      return this.items
        .filter((id) => exclude.indexOf(id) === -1)
        .map((id, idx) => Object.assign({ idx }, sc[id]))
        .sort((x, y) => y.score - x.score || x.idx - y.idx)
        .slice(0, k);
    }

    /** Human-readable explanation of why an item is suggested (transparency). */
    explain(id, date = new Date()) {
      const s = this.scores(date)[id];
      if (!s || this.t === 0) return 'Not enough history yet.';
      const labels = {
        frequency: 'you open it often',
        sequence: this.last ? 'you usually open it after "' + this.last + '"' : 'of your usual sequence',
        context: 'you tend to use it in the ' + CONTEXT_LABELS[contextBucket(date)],
      };
      const top = Object.keys(s.parts).sort((x, y) => s.parts[y] - s.parts[x])[0];
      const share = Math.round((s.parts[top] / s.score) * 100);
      return 'Suggested because ' + labels[top] + ' (' + share + '% of this score).';
    }

    /**
     * Learn from one selection. Before updating counts we score the
     * prediction (for metrics) and update the expert weights with the
     * Hedge rule  w_e <- w_e * P_e(actual)^eta, then renormalize.
     */
    observe(id, date = new Date()) {
      if (this.items.indexOf(id) === -1) return;

      // metrics on the prediction made *before* seeing this action
      if (this.t > 0) {
        const ranked = this.predict(this.items.length, date).map((p) => p.id);
        const rank = ranked.indexOf(id) + 1;
        this.stats.predictions++;
        if (rank === 1) this.stats.top1++;
        if (rank <= 3) this.stats.top3++;
        this.stats.rrSum += 1 / rank;
      }

      // online weight learning (Hedge / Bayesian model averaging)
      const dists = this.expertDistributions(date);
      this.experts.forEach((e) => {
        this.weights[e] *= Math.pow(dists[e][id], this.eta);
      });
      this.weights = normalize(this.weights);
      // keep a small floor so no expert is permanently silenced (handles drift)
      const floor = 0.02;
      this.experts.forEach((e) => (this.weights[e] = Math.max(this.weights[e], floor)));
      this.weights = normalize(this.weights);

      // update counts
      const decay = Math.pow(0.5, 1 / this.halfLife);
      for (const k in this.freq) this.freq[k] *= decay;
      this.freq[id] = (this.freq[id] || 0) + 1;

      if (this.last) {
        this.trans[this.last] = this.trans[this.last] || {};
        this.trans[this.last][id] = (this.trans[this.last][id] || 0) + 1;
      }
      const b = contextBucket(date);
      this.ctx[b][id] = (this.ctx[b][id] || 0) + 1;
      this.ctxTotals[b]++;

      this.last = id;
      this.t++;
    }

    metrics() {
      const n = this.stats.predictions || 1;
      return {
        predictions: this.stats.predictions,
        top1: this.stats.top1 / n,
        top3: this.stats.top3 / n,
        mrr: this.stats.rrSum / n,
      };
    }

    toJSON() {
      return {
        t: this.t, freq: this.freq, trans: this.trans, ctx: this.ctx,
        ctxTotals: this.ctxTotals, last: this.last, weights: this.weights, stats: this.stats,
      };
    }

    load(state) {
      if (!state) return this;
      ['t', 'freq', 'trans', 'ctx', 'ctxTotals', 'last', 'weights', 'stats'].forEach((k) => {
        if (state[k] !== undefined) this[k] = state[k];
      });
      return this;
    }
  }

  /* ============================================================= *
   * 2. ExpertiseModel: novice / intermediate / expert
   * ============================================================= */
  class ExpertiseModel {
    constructor(opts = {}) {
      this.smoothing = opts.smoothing != null ? opts.smoothing : 0.25; // EMA factor
      this.minSamples = opts.minSamples != null ? opts.minSamples : 6;
      this.reset();
    }
    reset() {
      this.n = 0;
      this.emaTime = null; // ms
      this.helpUses = 0;
      this.shortcutUses = 0;
    }
    /** @param {number} ms time from screen ready to selection; @param {boolean} viaShortcut */
    recordSelection(ms, viaShortcut = false) {
      const x = Math.max(0, Math.min(ms, 20000));
      this.emaTime = this.emaTime == null ? x : this.smoothing * x + (1 - this.smoothing) * this.emaTime;
      this.n++;
      if (viaShortcut) this.shortcutUses++;
    }
    recordHelp() { this.helpUses++; }

    /** Weighted evidence score in [0,1]; higher means more expert. */
    score() {
      if (this.n === 0) return 0;
      const speed = this.emaTime == null ? 0 : Math.max(0, Math.min(1, (4000 - this.emaTime) / 3000));
      const shortcuts = Math.min(1, this.shortcutUses / Math.max(1, this.n) * 2);
      const help = Math.min(1, this.helpUses / Math.max(1, this.n) * 3);
      const experience = Math.min(1, this.n / 30);
      return Math.max(0, Math.min(1, 0.45 * speed + 0.25 * shortcuts + 0.3 * experience - 0.3 * help));
    }
    level() {
      if (this.n < this.minSamples) return 'novice';
      const s = this.score();
      if (s >= 0.6) return 'expert';
      if (s >= 0.3) return 'intermediate';
      return 'novice';
    }
    toJSON() { return { n: this.n, emaTime: this.emaTime, helpUses: this.helpUses, shortcutUses: this.shortcutUses }; }
    load(s) { if (s) Object.assign(this, s); return this; }
  }

  /* ============================================================= *
   * 3. MotorModel: near-miss detection -> target scale
   * ============================================================= */
  class MotorModel {
    constructor(opts = {}) {
      this.window = opts.window || 20;
      this.reset();
    }
    reset() { this.events = []; } // true = near miss, false = clean hit
    recordHit() { this.push(false); }
    recordNearMiss() { this.push(true); }
    push(v) {
      this.events.push(v);
      if (this.events.length > this.window) this.events.shift();
    }
    missRate() {
      if (!this.events.length) return 0;
      return this.events.filter(Boolean).length / this.events.length;
    }
    /** Recommended UI scale factor for touch/click targets. */
    recommendedScale() {
      if (this.events.length < 5) return 1;
      const r = this.missRate();
      if (r >= 0.4) return 1.5;
      if (r >= 0.2) return 1.25;
      return 1;
    }
    toJSON() { return { events: this.events }; }
    load(s) { if (s && s.events) this.events = s.events; return this; }
  }

  /* ============================================================= *
   * 4. ThompsonSampler: Bernoulli bandit over presentations
   * ============================================================= */
  function randn(rng) {
    let u = 0, v = 0;
    while (u === 0) u = rng();
    while (v === 0) v = rng();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }
  // Marsaglia & Tsang (2000) gamma sampler
  function sampleGamma(k, rng) {
    if (k < 1) return sampleGamma(k + 1, rng) * Math.pow(rng(), 1 / k);
    const d = k - 1 / 3, c = 1 / Math.sqrt(9 * d);
    for (;;) {
      let x, v;
      do { x = randn(rng); v = 1 + c * x; } while (v <= 0);
      v = v * v * v;
      const u = rng();
      if (u < 1 - 0.0331 * x * x * x * x) return d * v;
      if (Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v;
    }
  }
  function sampleBeta(a, b, rng) {
    const x = sampleGamma(a, rng), y = sampleGamma(b, rng);
    return x / (x + y);
  }

  class ThompsonSampler {
    constructor(arms, rng = Math.random) {
      this.arms = arms.slice();
      this.rng = rng;
      this.reset();
    }
    reset() {
      this.params = {};
      this.arms.forEach((a) => (this.params[a] = { a: 1, b: 1 })); // uniform Beta(1,1) prior
    }
    choose() {
      let best = null, bestV = -1;
      this.arms.forEach((arm) => {
        const p = this.params[arm];
        const v = sampleBeta(p.a, p.b, this.rng);
        if (v > bestV) { bestV = v; best = arm; }
      });
      return best;
    }
    update(arm, reward) {
      if (!this.params[arm]) return;
      if (reward) this.params[arm].a++; else this.params[arm].b++;
    }
    mean(arm) { const p = this.params[arm]; return p.a / (p.a + p.b); }
    toJSON() { return { params: this.params }; }
    load(s) { if (s && s.params) this.params = s.params; return this; }
  }

  return {
    UserModel, ExpertiseModel, MotorModel, ThompsonSampler,
    contextBucket, CONTEXT_LABELS, _sampleBeta: sampleBeta,
  };
});
