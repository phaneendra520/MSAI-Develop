/*
 * AdaptiveUI - app.js
 * ---------------------------------------------------------------
 * User interface layer. Renders a stable grid of 12 tools (the
 * original, static system) and layers four runtime adaptations on top:
 *   - a "Suggested for you" split-menu row driven by UserModel
 *   - novice / intermediate / expert layouts driven by ExpertiseModel
 *   - larger targets when MotorModel detects near-miss clicks
 *   - presentation style chosen by a Thompson-sampling bandit
 * Every adaptation can be inspected ("Why?"), overridden, paused or reset.
 *
 * Author: Phaneendra Yerra (MSAI-631). License: MIT.
 */
(function () {
  'use strict';
  const E = window.AdaptiveEngine;

  const TOOLS = [
    { id: 'email',     label: 'Email',      icon: '✉',  key: 'e', desc: 'Read and send messages' },
    { id: 'calendar',  label: 'Calendar',   icon: '▦',  key: 'c', desc: 'Meetings and deadlines' },
    { id: 'tasks',     label: 'Tasks',      icon: '✓',  key: 't', desc: 'Your to-do list' },
    { id: 'notes',     label: 'Notes',      icon: '✎',  key: 'n', desc: 'Quick notes and drafts' },
    { id: 'files',     label: 'Files',      icon: '▤',  key: 'f', desc: 'Documents and shared folders' },
    { id: 'chat',      label: 'Team Chat',  icon: '☏',  key: 'h', desc: 'Talk with your team' },
    { id: 'reports',   label: 'Reports',    icon: '▥',  key: 'r', desc: 'Build and export reports' },
    { id: 'analytics', label: 'Analytics',  icon: '↗',  key: 'a', desc: 'Charts and KPIs' },
    { id: 'search',    label: 'Search',     icon: '⌕',  key: 's', desc: 'Find anything' },
    { id: 'learning',  label: 'Learning',   icon: '✦',  key: 'l', desc: 'Courses and tutorials' },
    { id: 'settings',  label: 'Settings',   icon: '⚙',  key: 'g', desc: 'Preferences and accounts' },
    { id: 'help',      label: 'Help Desk',  icon: '?',  key: 'p', desc: 'Get support' },
  ];
  const byId = Object.fromEntries(TOOLS.map((t) => [t.id, t]));
  const STORE_KEY = 'adaptiveui.v1';

  // ----- models --------------------------------------------------------
  const userModel = new E.UserModel(TOOLS.map((t) => t.id));
  const expertise = new E.ExpertiseModel();
  const motor = new E.MotorModel();
  const bandit = new E.ThompsonSampler(['bar', 'highlight']);

  const ui = {
    adaptOn: true,
    override: 'auto',
    arm: 'bar',
    predicted: [],
    readyAt: performance.now(),
    log: [],
  };

  // ----- persistence (wrapped: storage may be unavailable) ---------------
  function save() {
    try {
      localStorage.setItem(STORE_KEY, JSON.stringify({
        user: userModel.toJSON(), expertise: expertise.toJSON(), motor: motor.toJSON(),
        bandit: bandit.toJSON(), adaptOn: ui.adaptOn, override: ui.override,
      }));
    } catch (e) { /* ignore */ }
  }
  function load() {
    try {
      const s = JSON.parse(localStorage.getItem(STORE_KEY) || 'null');
      if (!s) return;
      userModel.load(s.user); expertise.load(s.expertise); motor.load(s.motor); bandit.load(s.bandit);
      ui.adaptOn = s.adaptOn !== false; ui.override = s.override || 'auto';
    } catch (e) { /* ignore */ }
  }

  // ----- helpers -------------------------------------------------------
  const $ = (id) => document.getElementById(id);
  function logEvent(msg) {
    ui.log.unshift(new Date().toLocaleTimeString() + '  ' + msg);
    ui.log = ui.log.slice(0, 8);
    $('log').innerHTML = ui.log.map((l) => '<li>' + l + '</li>').join('');
  }
  let toastTimer = null;
  function toast(msg) {
    const t = $('toast');
    t.textContent = msg; t.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => (t.hidden = true), 3200);
  }
  function currentLevel() {
    if (ui.override !== 'auto') return ui.override;
    return ui.adaptOn ? expertise.level() : 'novice';
  }

  // ----- rendering -----------------------------------------------------
  function tileHTML(tool, extraClass, source) {
    return (
      '<button class="tile ' + (extraClass || '') + '" role="listitem" data-id="' + tool.id + '" data-source="' + source + '">' +
        '<span class="icon" aria-hidden="true">' + tool.icon + '</span>' +
        '<span class="label">' + tool.label + '</span>' +
        '<span class="desc">' + tool.desc + '</span>' +
        '<kbd class="key">' + tool.key.toUpperCase() + '</kbd>' +
      '</button>'
    );
  }

  function renderDashboard() {
    const now = new Date();
    const level = currentLevel();
    document.body.className = 'mode-' + level;
    document.documentElement.style.setProperty('--scale', ui.adaptOn ? motor.recommendedScale() : 1);
    $('coach').hidden = level === 'expert';

    // choose presentation with the bandit, predict next tools
    const haveHistory = userModel.t >= 3;
    ui.arm = ui.adaptOn && haveHistory ? bandit.choose() : 'bar';
    ui.predicted = ui.adaptOn && haveHistory ? userModel.predict(3, now) : [];
    const predictedIds = ui.predicted.map((p) => p.id);

    // suggestion row (split menu)
    const showBar = ui.adaptOn && haveHistory && ui.arm === 'bar';
    $('suggestBar').hidden = !(ui.adaptOn);
    $('presentationTag').textContent = ui.adaptOn
      ? (haveHistory ? 'presentation: ' + (ui.arm === 'bar' ? 'suggestion row' : 'highlight in grid') : 'learning...')
      : '';
    if (!haveHistory) {
      $('suggestList').innerHTML = '<p class="muted">Open a few tools and suggestions will appear here.</p>';
    } else if (showBar) {
      $('suggestList').innerHTML = ui.predicted.map((p) =>
        '<div class="suggest-item">' + tileHTML(byId[p.id], 'suggested', 'suggest') +
        '<button class="why link" data-why="' + p.id + '">Why?</button></div>'
      ).join('');
    } else {
      $('suggestList').innerHTML = '<p class="muted">Your likely next tools are highlighted in the grid below.</p>';
    }

    // stable grid (never reordered: preserves spatial memory)
    $('grid').innerHTML = TOOLS.map((t) => {
      const hl = ui.adaptOn && haveHistory && ui.arm === 'highlight' && predictedIds.indexOf(t.id) !== -1;
      return tileHTML(t, hl ? 'highlight' : '', hl ? 'highlight' : 'grid');
    }).join('');

    renderInsights();
    $('panel').hidden = true;
    $('grid').hidden = false;
    ui.readyAt = performance.now();
  }

  function renderInsights() {
    const level = currentLevel();
    $('levelBadge').textContent = level + (ui.override !== 'auto' ? ' (manual)' : '');
    const secs = expertise.emaTime == null ? 'n/a' : (expertise.emaTime / 1000).toFixed(1) + ' s';
    $('levelWhy').textContent = 'Avg. selection time ' + secs + ', ' + expertise.shortcutUses +
      ' shortcut uses, ' + expertise.helpUses + ' help requests, ' + expertise.n + ' selections.';

    const names = { frequency: 'Frequency', sequence: 'Sequence (Markov)', context: 'Time of day' };
    $('weights').innerHTML = userModel.experts.map((e) => {
      const w = Math.round(userModel.weights[e] * 100);
      return '<div class="bar-row"><span>' + names[e] + '</span><div class="bar"><i style="width:' + w + '%"></i></div><b>' + w + '%</b></div>';
    }).join('');

    const m = userModel.metrics();
    $('kTop3').textContent = Math.round(m.top3 * 100) + '%';
    $('kTop1').textContent = Math.round(m.top1 * 100) + '%';
    $('kN').textContent = userModel.t;

    $('bandit').innerHTML = bandit.arms.map((a) => {
      const p = bandit.params[a];
      const label = a === 'bar' ? 'Suggestion row' : 'Highlight in grid';
      return '<div class="bar-row"><span>' + label + '</span><div class="bar"><i style="width:' +
        Math.round(bandit.mean(a) * 100) + '%"></i></div><b>' + (p.a - 1) + '/' + (p.a + p.b - 2) + '</b></div>';
    }).join('') + '<p class="muted">Successes / trials. Thompson sampling picks the style that helps you most.</p>';

    const sc = ui.adaptOn ? motor.recommendedScale() : 1;
    $('scaleBadge').textContent = Math.round(sc * 100) + '%';
    $('missRate').textContent = 'near-miss rate ' + Math.round(motor.missRate() * 100) + '% (last ' + motor.events.length + ' clicks)';
  }

  // ----- interaction handling -----------------------------------------
  function select(id, source) {
    const elapsed = performance.now() - ui.readyAt;
    const tool = byId[id];
    if (!tool) return;

    if (ui.adaptOn) {
      expertise.recordSelection(elapsed, source === 'shortcut');
      const wasPredicted = ui.predicted.some((p) => p.id === id);
      if (ui.predicted.length && source !== 'shortcut') {
        const reward = wasPredicted && (source === 'suggest' || source === 'highlight');
        bandit.update(ui.arm, reward);
      }
      userModel.observe(id, new Date());
      save();
    }
    logEvent('opened ' + tool.label + ' via ' + source + ' (' + (elapsed / 1000).toFixed(1) + ' s)');

    $('panelTitle').textContent = tool.icon + '  ' + tool.label;
    $('panelBody').textContent = tool.desc + '. (Placeholder workspace: in a full product the ' +
      tool.label + ' module would load here.) Press Back or Esc to return.';
    $('grid').hidden = true;
    $('suggestBar').hidden = true;
    $('panel').hidden = false;
  }

  document.addEventListener('click', (ev) => {
    const why = ev.target.closest('[data-why]');
    if (why) {
      toast(userModel.explain(why.getAttribute('data-why'), new Date()));
      return;
    }
    const tile = ev.target.closest('.tile');
    if (tile) {
      if (ui.adaptOn) motor.recordHit();
      select(tile.getAttribute('data-id'), tile.getAttribute('data-source'));
      return;
    }
    // near-miss detection: click landed close to (but outside) a target
    if (!ui.adaptOn || $('grid').hidden) return;
    // only empty space in the tool area counts; clicks on controls are intentional
    if (ev.target.closest('button, select, input, a, label, .insights, .topbar')) return;
    if (!ev.target.closest('.workspace')) return;
    const tiles = document.querySelectorAll('.tile');
    let min = Infinity;
    tiles.forEach((t) => {
      const r = t.getBoundingClientRect();
      const dx = Math.max(r.left - ev.clientX, 0, ev.clientX - r.right);
      const dy = Math.max(r.top - ev.clientY, 0, ev.clientY - r.bottom);
      min = Math.min(min, Math.hypot(dx, dy));
    });
    if (min <= 24) {
      const before = motor.recommendedScale();
      motor.recordNearMiss();
      const after = motor.recommendedScale();
      logEvent('near-miss click (' + Math.round(min) + ' px from a target)');
      if (after !== before) {
        toast('Targets enlarged to ' + Math.round(after * 100) + '% to make them easier to hit.');
        document.documentElement.style.setProperty('--scale', after);
      }
      renderInsights();
      save();
    }
  });

  document.addEventListener('keydown', (ev) => {
    if (ev.key === 'Escape' && !$('panel').hidden) { renderDashboard(); return; }
    if (ev.target.tagName === 'SELECT' || ev.target.tagName === 'INPUT') return;
    if (ev.ctrlKey || ev.metaKey || ev.altKey || $('grid').hidden) return;
    const tool = TOOLS.find((t) => t.key === ev.key.toLowerCase());
    if (tool) select(tool.id, 'shortcut');
  });

  $('btnBack').addEventListener('click', renderDashboard);
  $('btnHelp').addEventListener('click', () => {
    if (ui.adaptOn) expertise.recordHelp();
    toast('Tip: each tile has a keyboard shortcut (the letter in the corner). The Suggested row updates as you work.');
    logEvent('asked for help');
    renderInsights(); save();
  });
  $('toggleAdapt').addEventListener('change', (ev) => {
    ui.adaptOn = ev.target.checked;
    ev.target.nextElementSibling.textContent = ui.adaptOn ? 'Adaptation on' : 'Adaptation off';
    logEvent('adaptation ' + (ui.adaptOn ? 'enabled' : 'paused (static interface)'));
    save(); renderDashboard();
  });
  $('modeOverride').addEventListener('change', (ev) => {
    ui.override = ev.target.value;
    logEvent('interface level set to ' + ui.override);
    save(); renderDashboard();
  });
  $('btnReset').addEventListener('click', () => {
    userModel.reset(); expertise.reset(); motor.reset(); bandit.reset();
    ui.log = []; $('log').innerHTML = '';
    try { localStorage.removeItem(STORE_KEY); } catch (e) { /* ignore */ }
    toast('Learning reset. The interface is back to its default state.');
    renderDashboard();
  });

  // Demo: replays a realistic routine so the adaptation can be seen quickly.
  $('btnDemo').addEventListener('click', () => {
    const routines = {
      morning: ['email', 'calendar', 'tasks', 'chat'],
      afternoon: ['reports', 'analytics', 'files', 'chat'],
      evening: ['notes', 'learning'],
    };
    const day = new Date();
    let n = 0;
    for (let d = 0; d < 5; d++) {
      [['morning', 9], ['afternoon', 14], ['evening', 19]].forEach(([slot, hour]) => {
        routines[slot].forEach((id, i) => {
          const when = new Date(day); when.setHours(hour, i * 5, 0, 0);
          const pick = Math.random() < 0.1 ? TOOLS[Math.floor(Math.random() * TOOLS.length)].id : id;
          const predicted = userModel.t >= 3 ? userModel.predict(3, when).map((p) => p.id) : [];
          if (predicted.length) bandit.update('bar', predicted.indexOf(pick) !== -1 && Math.random() < 0.8);
          userModel.observe(pick, when);
          expertise.recordSelection(900 + Math.random() * 600, Math.random() < 0.4);
          motor.recordHit();
          n++;
        });
      });
    }
    save();
    logEvent('demo replayed ' + n + ' simulated selections');
    toast('Replayed ' + n + ' interactions (5 simulated workdays). Notice the Suggested row and the interface level.');
    renderDashboard();
  });

  // ----- boot -----------------------------------------------------------
  load();
  $('toggleAdapt').checked = ui.adaptOn;
  $('toggleAdapt').nextElementSibling.textContent = ui.adaptOn ? 'Adaptation on' : 'Adaptation off';
  $('modeOverride').value = ui.override;
  renderDashboard();
})();
