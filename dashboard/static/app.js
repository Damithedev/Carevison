/* Fall-detection dashboard: results pages, scenario comparison and the live video runner.
 * Plain JavaScript and inline SVG, so the page works offline. */
(() => {
  'use strict';

  const COLORS = { C1: '#2563eb', C2: '#d97706', C3: '#059669', C4: '#7c3aed' };
  const CFG_NAME = {
    C1: 'Baseline (application rules)',
    C2: 'Normalised',
    C3: 'Stillness check',
    C4: 'Normalised + stillness',
  };
  const PARAM_NAME = {
    angle_increase: 'Angle increase',
    tilt: 'Tilt',
    angle_change: 'Angle change',
    movement: 'Significant movement',
    box_still: 'Stillness box change',
    still_frames: 'Stillness window',
  };
  const PARAM_UNIT = { angle_increase: '°', tilt: '°', angle_change: '°', movement: 'px', box_still: 'px', still_frames: 'frames' };
  const MAX_COMPARE = 6;
  const DEFAULT_PICKS = ['UR Fall cam0 RGB|C1|app', 'UR Fall cam0 RGB|C2|app', 'UR Fall cam0 RGB|C3|app', 'UR Fall cam0 RGB|C4|app'];

  const state = {
    status: null, scenarios: [], sweeps: [], tests: [], robustness: null, videos: [],
    picked: new Set(DEFAULT_PICKS), runs: [], pollTimer: null,
  };

  // ------------------------------------------------------------------ helpers
  const $ = (sel) => document.querySelector(sel);
  const esc = (v) => String(v === null || v === undefined ? '' : v)
    .replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const num = (x, d = 2) => (x === null || x === undefined || Number.isNaN(Number(x))) ? '–' : Number(x).toFixed(d);
  const fph = (x) => {
    if (x === null || x === undefined || Number.isNaN(Number(x))) return '–';
    return Number(x) >= 10 ? Math.round(Number(x)).toString() : Number(x).toFixed(1);
  };
  const range = (pair, f) => (pair && pair.length === 2) ? `${f(pair[0])} to ${f(pair[1])}` : '';
  const pValue = (p) => (p === null || p === undefined) ? '–' : (p < 0.001 ? '< 0.001' : num(p, 3));
  const short = (ds) => (ds || '').startsWith('UR') ? 'UR Fall' : 'Le2i';

  async function api(path, options) {
    const res = await fetch(path, options);
    let body = {};
    try { body = await res.json(); } catch (e) { body = {}; }
    if (!res.ok) throw new Error(body.error || `Request failed (${res.status})`);
    return body;
  }

  function el(html) {
    const t = document.createElement('template');
    t.innerHTML = html.trim();
    return t.content.firstElementChild;
  }

  // ------------------------------------------------------------------ SVG charts
  function scatterChart(points) {
    const W = 760, H = 420, L = 64, R = 24, T = 16, B = 52;
    const iw = W - L - R, ih = H - T - B;
    const lx = (v) => L + (Math.log10(Math.max(v, 1)) / Math.log10(2000)) * iw;
    const ly = (v) => T + (1 - v) * ih;
    let g = '';
    [0, 0.25, 0.5, 0.75, 1].forEach((v) => {
      g += `<line class="grid" x1="${L}" x2="${W - R}" y1="${ly(v)}" y2="${ly(v)}"/>`;
      g += `<text x="${L - 8}" y="${ly(v) + 4}" text-anchor="end">${v.toFixed(2)}</text>`;
    });
    [1, 10, 100, 1000].forEach((v) => {
      g += `<line class="grid" x1="${lx(v)}" x2="${lx(v)}" y1="${T}" y2="${T + ih}"/>`;
      g += `<text x="${lx(v)}" y="${T + ih + 18}" text-anchor="middle">${v}</text>`;
    });
    g += `<line class="axis" x1="${L}" x2="${W - R}" y1="${T + ih}" y2="${T + ih}"/>`;
    g += `<line class="axis" x1="${L}" x2="${L}" y1="${T}" y2="${T + ih}"/>`;
    g += `<text x="${L + iw / 2}" y="${H - 8}" text-anchor="middle">False alarms per hour (log scale)</text>`;
    g += `<text transform="translate(16 ${T + ih / 2}) rotate(-90)" text-anchor="middle">Sensitivity</text>`;
    points.forEach((p) => {
      const x = lx(p.x), y = ly(p.y);
      if (p.lo !== undefined && p.hi !== undefined) {
        g += `<line x1="${x}" x2="${x}" y1="${ly(p.lo)}" y2="${ly(p.hi)}" stroke="${p.color}" stroke-width="2" opacity=".45"/>`;
      }
      const mark = p.shape === 'tri'
        ? `<polygon points="${x},${y - 9} ${x + 9},${y + 7} ${x - 9},${y + 7}" fill="${p.color}" stroke="#fff" stroke-width="1.5"/>`
        : `<circle cx="${x}" cy="${y}" r="7" fill="${p.color}" stroke="#fff" stroke-width="1.5"/>`;
      g += mark + `<text class="label" x="${x + 12}" y="${y + 4}">${esc(p.label)}</text>`;
    });
    return `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Sensitivity against false alarms per hour">${g}</svg>`;
  }

  function lineChart(points, opts) {
    const W = 520, H = 290, L = 58, R = 18, T = 14, B = 44;
    const iw = W - L - R, ih = H - T - B;
    const xs = points.map((p) => p.x);
    const xmin = Math.min(...xs), xmax = Math.max(...xs);
    const span = (xmax - xmin) || 1;
    const yMin = opts.yMin !== undefined ? opts.yMin : 0;
    const yMax = opts.yMax !== undefined ? opts.yMax : (Math.max(...points.map((p) => p.y)) * 1.15 || 1);
    const lx = (v) => L + ((v - xmin) / span) * iw;
    const ly = (v) => T + (1 - (v - yMin) / ((yMax - yMin) || 1)) * ih;
    let g = '';
    for (let i = 0; i <= 4; i += 1) {
      const v = yMin + ((yMax - yMin) * i) / 4;
      g += `<line class="grid" x1="${L}" x2="${W - R}" y1="${ly(v)}" y2="${ly(v)}"/>`;
      g += `<text x="${L - 8}" y="${ly(v) + 4}" text-anchor="end">${opts.fmt(v)}</text>`;
    }
    points.forEach((p) => {
      g += `<text x="${lx(p.x)}" y="${T + ih + 18}" text-anchor="middle">${esc(p.x)}</text>`;
    });
    g += `<line class="axis" x1="${L}" x2="${W - R}" y1="${T + ih}" y2="${T + ih}"/>`;
    const line = points.map((p) => `${lx(p.x)},${ly(p.y)}`).join(' ');
    g += `<polyline points="${line}" fill="none" stroke="${opts.color}" stroke-width="2.5"/>`;
    points.forEach((p) => {
      const r = p.isDefault ? 8 : 5;
      g += `<circle cx="${lx(p.x)}" cy="${ly(p.y)}" r="${r}" fill="${p.isDefault ? '#111827' : opts.color}" stroke="#fff" stroke-width="2"/>`;
      if (p.isDefault) {
        g += `<text x="${lx(p.x)}" y="${ly(p.y) - 12}" text-anchor="middle" class="label">default</text>`;
      }
    });
    g += `<text x="${L + iw / 2}" y="${H - 6}" text-anchor="middle">${esc(opts.xLabel)}</text>`;
    return `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(opts.title)}">${g}</svg>`;
  }

  function barChart(groups, colours) {
    const W = 760, H = 320, L = 56, R = 16, T = 16, B = 60;
    const iw = W - L - R, ih = H - T - B;
    const gw = iw / Math.max(groups.length, 1);
    const count = Math.max(1, ...groups.map((grp) => grp.bars.length));
    const bw = Math.min(34, (gw * 0.7) / count);
    const ly = (v) => T + (1 - v) * ih;
    let g = '';
    [0, 0.25, 0.5, 0.75, 1].forEach((v) => {
      g += `<line class="grid" x1="${L}" x2="${W - R}" y1="${ly(v)}" y2="${ly(v)}"/>`;
      g += `<text x="${L - 8}" y="${ly(v) + 4}" text-anchor="end">${v.toFixed(2)}</text>`;
    });
    groups.forEach((grp, gi) => {
      const cx = L + gi * gw + gw / 2;
      grp.bars.forEach((b, bi) => {
        const x = cx - (count * bw) / 2 + bi * bw + bw * 0.1;
        const top = ly(b.value);
        const colour = colours[b.config] || '#667085';
        g += `<rect x="${x}" y="${top}" width="${bw * 0.8}" height="${T + ih - top}" fill="${colour}" rx="3"/>`;
        if (b.lo !== undefined && b.hi !== undefined) {
          const mx = x + (bw * 0.8) / 2;
          g += `<line x1="${mx}" x2="${mx}" y1="${ly(b.lo)}" y2="${ly(b.hi)}" stroke="#101828" stroke-width="1.5"/>`;
        }
        g += `<text x="${x + (bw * 0.8) / 2}" y="${top - 6}" text-anchor="middle" class="label">${num(b.value, 2)}</text>`;
      });
      g += `<text x="${cx}" y="${T + ih + 22}" text-anchor="middle" class="label">${esc(grp.label)}</text>`;
    });
    g += `<line class="axis" x1="${L}" x2="${W - R}" y1="${T + ih}" y2="${T + ih}"/>`;
    return `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Sensitivity by scene">${g}</svg>`;
  }

  function legend(items) {
    return `<div class="legend">${items.map((it) => `<span><i class="cfg-dot" style="background:${it.color}"></i>${esc(it.label)}</span>`).join('')}</div>`;
  }

  // ------------------------------------------------------------------ results page
  function renderResults() {
    const dataset = $('#results-dataset').value;
    const merged = $('#results-merge').value === 'merge';
    const rows = state.scenarios
      .filter((s) => s.dataset === dataset && s.merge === merged)
      .sort((a, b) => a.config.localeCompare(b.config));
    $('#results-title').textContent = rows.length
      ? `${dataset}: ${rows[0].falls} falls, ${rows[0].adl_videos} daily-activity videos`
      : 'No results for this selection';
    if (!rows.length) { $('#results-table').innerHTML = ''; return; }
    const body = rows.map((s) => {
      const badge = s.config === 'C1' ? '<span class="badge">application</span>'
        : (s.config === 'C3' || s.config === 'C4') ? '<span class="badge warn">offline only</span>' : '';
      const note = s.note ? `<tr class="note-row"><td colspan="8">${esc(s.note)}</td></tr>` : '';
      return `<tr class="${s.config === 'C1' ? 'highlight' : ''}">
        <td><span class="cfg-dot" style="background:${COLORS[s.config]}"></span><b>${s.config}</b> ${esc(CFG_NAME[s.config])}${badge}</td>
        <td class="num">${s.TP} of ${s.falls}<small>${s.FN} missed</small></td>
        <td class="num">${num(s.sensitivity)}<span class="ci">${range(s.sensitivity_wilson95, (v) => num(v))}</span></td>
        <td class="num">${num(s.specificity)}<span class="ci">${range(s.specificity_wilson95, (v) => num(v))}</span></td>
        <td class="num">${num(s.precision)}<span class="ci">${range(s.precision_wilson95, (v) => num(v))}</span></td>
        <td class="num">${num(s.F1)}</td>
        <td class="num">${fph(s.false_alarms_per_hour)}<span class="ci">${range(s.false_alarms_per_hour_exact95, fph)}</span><small>${s.FP} alarms</small></td>
        <td class="num">${num(s.latency_s_median, 2)} s<span class="ci">${range(s.latency_s_range, (v) => num(v, 2))}</span></td>
      </tr>${note}`;
    }).join('');
    $('#results-table').innerHTML = `<table>
      <thead><tr>
        <th>Configuration</th><th class="num">Falls detected</th><th class="num">Sensitivity (95% CI)</th>
        <th class="num">Specificity (95% CI)</th><th class="num">Precision (95% CI)</th><th class="num">F1</th>
        <th class="num">False alarms per hour (95% CI)</th><th class="num">Latency, median (range)</th>
      </tr></thead><tbody>${body}</tbody></table>`;
  }

  // ------------------------------------------------------------------ compare page
  function buildPicker() {
    const box = $('#compare-picker');
    box.innerHTML = state.scenarios.map((s) => {
      const checked = state.picked.has(s.id) ? 'checked' : '';
      const extra = s.merge ? ' · 1 s merge' : '';
      return `<label><input type="checkbox" data-id="${esc(s.id)}" ${checked}>
        <span><b>${s.config}</b> · ${esc(short(s.dataset))}${extra}<small>${esc(CFG_NAME[s.config])}</small></span></label>`;
    }).join('');
    box.querySelectorAll('input').forEach((input) => {
      input.addEventListener('change', (ev) => {
        const id = ev.target.dataset.id;
        if (ev.target.checked) {
          if (state.picked.size >= MAX_COMPARE) {
            ev.target.checked = false;
            return;
          }
          state.picked.add(id);
        } else {
          state.picked.delete(id);
        }
        renderCompare();
      });
    });
  }

  function renderCompare() {
    const chosen = state.scenarios.filter((s) => state.picked.has(s.id));
    const points = chosen.map((s) => ({
      x: s.false_alarms_per_hour === null ? 0 : s.false_alarms_per_hour,
      y: s.sensitivity,
      lo: s.sensitivity_wilson95 ? s.sensitivity_wilson95[0] : undefined,
      hi: s.sensitivity_wilson95 ? s.sensitivity_wilson95[1] : undefined,
      color: COLORS[s.config],
      shape: short(s.dataset) === 'Le2i' ? 'tri' : 'circle',
      label: `${s.config} ${short(s.dataset)}${s.merge ? ' + merge' : ''}`,
    }));
    $('#compare-chart').innerHTML = chosen.length
      ? scatterChart(points)
      : '<p class="muted">Pick at least one scenario above.</p>';
    if (!chosen.length) { $('#compare-table').innerHTML = ''; return; }
    const rows = chosen.map((s) => `<tr>
      <td><span class="cfg-dot" style="background:${COLORS[s.config]}"></span><b>${s.config}</b> ${esc(short(s.dataset))}${s.merge ? ' <span class="badge">1 s merge</span>' : ''}${s.note ? `<small>${esc(s.note)}</small>` : ''}</td>
      <td class="num">${s.TP} of ${s.falls}</td>
      <td class="num">${num(s.sensitivity)}<span class="ci">${range(s.sensitivity_wilson95, (v) => num(v))}</span></td>
      <td class="num">${num(s.specificity)}</td>
      <td class="num">${num(s.precision)}</td>
      <td class="num">${num(s.F1)}</td>
      <td class="num">${fph(s.false_alarms_per_hour)}<span class="ci">${range(s.false_alarms_per_hour_exact95, fph)}</span></td>
      <td class="num">${num(s.latency_s_median)} s</td>
    </tr>`).join('');
    $('#compare-table').innerHTML = `<table><thead><tr>
      <th>Scenario</th><th class="num">Falls detected</th><th class="num">Sensitivity (95% CI)</th>
      <th class="num">Specificity</th><th class="num">Precision</th><th class="num">F1</th>
      <th class="num">False alarms per hour (95% CI)</th><th class="num">Latency</th>
    </tr></thead><tbody>${rows}</tbody></table>`;
  }

  // ------------------------------------------------------------------ threshold sweep
  function sweepBlock(dataset) {
    return state.sweeps.find((b) => b.dataset === dataset) || { rows: [] };
  }

  function renderSweepControls() {
    const datasetSel = $('#sweep-dataset');
    if (!datasetSel.options.length) {
      datasetSel.innerHTML = state.sweeps.map((b) => `<option>${esc(b.dataset)}</option>`).join('');
    }
    const dataset = datasetSel.value;
    const configs = [...new Set(sweepBlock(dataset).rows.map((r) => r.config))].sort();
    const cfgSel = $('#sweep-config');
    const previousCfg = cfgSel.value;
    cfgSel.innerHTML = configs.map((c) => `<option ${c === previousCfg ? 'selected' : ''}>${c}</option>`).join('');
    const config = cfgSel.value || configs[0];
    const thresholds = [...new Set(sweepBlock(dataset).rows.filter((r) => r.config === config).map((r) => r.threshold))];
    const thSel = $('#sweep-threshold');
    const previousTh = thSel.value;
    thSel.innerHTML = thresholds.map((t) => `<option value="${esc(t)}" ${t === previousTh ? 'selected' : ''}>${esc(PARAM_NAME[t] || t)}</option>`).join('');
    return { dataset, config, threshold: thSel.value || thresholds[0] };
  }

  function renderSweep() {
    const { dataset, config, threshold } = renderSweepControls();
    const rows = sweepBlock(dataset).rows
      .filter((r) => r.config === config && r.threshold === threshold)
      .sort((a, b) => a.value - b.value);
    if (!rows.length) {
      $('#sweep-sens').innerHTML = '<p class="muted">No sweep for this selection.</p>';
      $('#sweep-fph').innerHTML = '';
      $('#sweep-table').innerHTML = '';
      return;
    }
    const unit = PARAM_UNIT[threshold] ? ` (${PARAM_UNIT[threshold]})` : '';
    $('#sweep-note').textContent = `${config} on ${dataset}: ${PARAM_NAME[threshold] || threshold}${unit} is varied on its own, with the other thresholds at their defaults. The sweep was run after the configurations were fixed, on the same labels, so it describes sensitivity and is not a basis for choosing thresholds.`;
    const pts = (key) => rows.map((r) => ({ x: r.value, y: r[key], isDefault: r.default }));
    $('#sweep-sens').innerHTML = lineChart(pts('sensitivity'), {
      color: COLORS[config], title: 'Sensitivity by threshold value', xLabel: `${PARAM_NAME[threshold] || threshold}${unit}`,
      yMin: 0, yMax: 1, fmt: (v) => v.toFixed(2),
    });
    $('#sweep-fph').innerHTML = lineChart(
      rows.map((r) => ({ x: r.value, y: r.false_alarms_per_hour, isDefault: r.default })),
      { color: COLORS[config], title: 'False alarms per hour by threshold value', xLabel: `${PARAM_NAME[threshold] || threshold}${unit}`,
        yMin: 0, fmt: (v) => fph(v) },
    );
    const body = rows.map((r) => `<tr class="${r.default ? 'is-default' : ''}">
      <td class="num">${r.value}${r.default ? ' <span class="badge">default</span>' : ''}</td>
      <td class="num">${r.TP}</td><td class="num">${r.FP}</td>
      <td class="num">${num(r.sensitivity)}</td><td class="num">${num(r.specificity)}</td>
      <td class="num">${fph(r.false_alarms_per_hour)}</td><td class="num">${num(r.latency_s_median)} s</td>
    </tr>`).join('');
    $('#sweep-table').innerHTML = `<table><thead><tr>
      <th class="num">Value</th><th class="num">Falls detected</th><th class="num">False alarms</th>
      <th class="num">Sensitivity</th><th class="num">Specificity</th><th class="num">False alarms per hour</th><th class="num">Latency</th>
    </tr></thead><tbody>${body}</tbody></table>`;
  }

  // ------------------------------------------------------------------ Le2i by scene
  function renderScenes() {
    const data = state.robustness;
    if (!data) { $('#scenes-table').innerHTML = '<p class="muted">Run the Le2i scene breakdown first.</p>'; return; }
    const showAll = $('#scenes-all').checked;
    const configs = data.rows.filter((r) => showAll || r.config === 'C1' || r.config === 'C3');
    const bars = [];
    const groups = data.rows[0].scenes.map((s) => ({ label: s.scene, bars: [] }));
    configs.forEach((cfg) => {
      cfg.scenes.forEach((s, i) => {
        groups[i].bars.push({ value: s.sensitivity, lo: s.sensitivity_wilson95 ? s.sensitivity_wilson95[0] : undefined,
          hi: s.sensitivity_wilson95 ? s.sensitivity_wilson95[1] : undefined, config: cfg.config });
      });
      bars.push(cfg.config);
    });
    $('#scenes-chart').innerHTML = legend(bars.map((c) => ({ label: `${c} ${CFG_NAME[c]}`, color: COLORS[c] })))
      + barChart(groups, COLORS);
    const body = configs.map((cfg) => {
      const head = `<tr class="highlight"><td colspan="9"><span class="cfg-dot" style="background:${COLORS[cfg.config]}"></span><b>${cfg.config}</b> ${esc(CFG_NAME[cfg.config])}${cfg.note ? ` <span class="badge warn">not interpreted on Le2i</span>` : ''}</td></tr>`;
      const scenes = cfg.scenes.map((s) => {
        const noAdl = s.adl_videos === 0;
        const fpCell = noAdl
          ? `<td class="num">–<span class="ci">no daily-activity videos</span></td>`
          : `<td class="num">${fph(s.false_alarms_per_hour)}<span class="ci">${range(s.false_alarms_per_hour_exact95, fph)}</span></td>`;
        return `<tr>
          <td>${esc(s.scene)}</td><td class="num">${s.falls}</td><td class="num">${s.adl_videos}</td>
          <td class="num">${s.TP}</td>
          <td class="num">${num(s.sensitivity)}<span class="ci">${range(s.sensitivity_wilson95, (v) => num(v))}</span></td>
          <td class="num">${s.specificity === null ? '–' : num(s.specificity)}</td>
          ${fpCell}
          <td class="num">${num(s.precision)}</td>
          <td class="num">${num(s.latency_s_median)} s</td>
        </tr>`;
      }).join('');
      const a = cfg.all_scenes;
      const total = `<tr class="is-default"><td>All scenes</td><td class="num">${a.falls}</td><td class="num">${a.adl_videos}</td>
        <td class="num">${a.TP}</td><td class="num">${num(a.sensitivity)}<span class="ci">${range(a.sensitivity_wilson95, (v) => num(v))}</span></td>
        <td class="num">${num(a.specificity)}</td><td class="num">${fph(a.false_alarms_per_hour)}<span class="ci">${range(a.false_alarms_per_hour_exact95, fph)}</span></td>
        <td class="num">${num(a.precision)}</td><td class="num">${num(a.latency_s_median)} s</td></tr>`;
      return head + scenes + total;
    }).join('');
    $('#scenes-table').innerHTML = `<table><thead><tr>
      <th>Scene</th><th class="num">Falls</th><th class="num">Daily-activity videos</th><th class="num">Detected</th>
      <th class="num">Sensitivity (95% CI)</th><th class="num">Specificity</th><th class="num">False alarms per hour (95% CI)</th>
      <th class="num">Precision</th><th class="num">Latency</th>
    </tr></thead><tbody>${body}</tbody></table>`;
  }

  // ------------------------------------------------------------------ paired tests
  function renderPaired() {
    if (!state.tests.length) { $('#paired-table').innerHTML = '<p class="muted">No paired tests found.</p>'; return; }
    const rows = state.tests.map((t) => `<tr>
      <td>${esc(t.dataset)}</td><td><b>${esc(t.comparison)}</b></td><td class="num">${t.falls}</td>
      <td class="num">${t.detected_by_first_only}</td><td class="num">${t.detected_by_second_only}</td>
      <td class="num">${pValue(t.p_exact)}</td></tr>`).join('');
    $('#paired-table').innerHTML = `<table><thead><tr>
      <th>Dataset</th><th>Comparison</th><th class="num">Falls</th>
      <th class="num">Detected by the first only</th><th class="num">Detected by the second only</th><th class="num">Exact p</th>
    </tr></thead><tbody>${rows}</tbody></table>`;
  }

  // ------------------------------------------------------------------ live video
  function setLiveMessage(text, isError) {
    const node = $('#live-message');
    node.textContent = text || '';
    node.style.color = isError ? 'var(--danger)' : '';
  }

  function renderStatus() {
    const s = state.status;
    const pill = $('#status');
    if (!s) { pill.innerHTML = '<span class="pill warn">Status unavailable</span>'; return; }
    const resultsOk = Object.values(s.results).every(Boolean);
    pill.innerHTML = `
      <span class="pill ${resultsOk ? 'ok' : 'warn'}">${resultsOk ? 'Results loaded' : 'Some results missing'}</span>
      <span class="pill ${s.live_ready ? 'ok' : 'warn'}" title="${esc(s.live_problem || '')}">${s.live_ready ? 'Live analysis ready' : 'Live analysis not set up'}</span>
      ${s.ldev_px ? `<span class="pill">Ldev ${num(s.ldev_px, 2)} px</span>` : ''}`;
    const notice = $('#live-problem');
    if (s.live_problem) {
      notice.hidden = false;
      notice.textContent = s.live_problem;
    } else {
      notice.hidden = true;
    }
    $('#live-run').disabled = !s.live_ready;
  }

  function buildLiveControls() {
    const s = state.status;
    if (!s) return;
    const cfgSel = $('#live-config');
    if (!cfgSel.options.length) {
      cfgSel.innerHTML = Object.keys(s.configs).map((c) => `<option value="${c}">${c} · ${esc(CFG_NAME[c])}</option>`).join('');
      cfgSel.addEventListener('change', updateConfigHint);
    }
    const holder = $('#live-params');
    if (!holder.children.length) {
      holder.innerHTML = Object.entries(s.parameters).map(([name, p]) => `<div class="param-row">
        <span>${esc(PARAM_NAME[name] || name)} <span class="muted">(${esc(p.unit)})</span></span>
        <input type="number" step="0.5" min="${p.min}" max="${p.max}" data-param="${name}" value="${p.default}">
        <small>Default ${p.default} ${esc(p.unit)} · allowed ${p.min} to ${p.max}</small></div>`).join('');
    }
    updateConfigHint();
  }

  function updateConfigHint() {
    const cfg = $('#live-config').value;
    const meaning = state.status && state.status.configs[cfg];
    $('#live-config-hint').textContent = meaning || '';
  }

  function readParams() {
    const out = {};
    document.querySelectorAll('#live-params input[data-param]').forEach((input) => {
      const value = Number(input.value);
      if (input.value === '' || Number.isNaN(value)) throw new Error(`Enter a number for ${PARAM_NAME[input.dataset.param]}`);
      out[input.dataset.param] = value;
    });
    return out;
  }

  function resetParams() {
    if (!state.status) return;
    document.querySelectorAll('#live-params input[data-param]').forEach((input) => {
      input.value = state.status.parameters[input.dataset.param].default;
    });
  }

  function renderVideos(selectId) {
    const sel = $('#live-video');
    const previous = selectId || sel.value;
    const repo = state.videos.filter((v) => v.source === 'repository');
    const uploaded = state.videos.filter((v) => v.source === 'uploaded');
    const opt = (v) => `<option value="${esc(v.id)}" ${v.id === previous ? 'selected' : ''}>${esc(v.name)} (${v.megabytes} MB)</option>`;
    sel.innerHTML = `<option value="">Choose a video</option>
      ${repo.length ? `<optgroup label="Repository">${repo.map(opt).join('')}</optgroup>` : ''}
      ${uploaded.length ? `<optgroup label="Uploaded">${uploaded.map(opt).join('')}</optgroup>` : ''}`;
  }

  function renderJobProgress(job) {
    const wrap = $('#live-progress-wrap');
    wrap.hidden = false;
    $('#live-progress').style.width = `${Math.round((job.progress || 0) * 100)}%`;
    setLiveMessage(job.message || '');
  }

  function renderLiveResult(result) {
    const alarms = result.alarms;
    const first = alarms.length ? alarms[0].start_s : null;
    const stats = `<div class="summary">
      <div class="stat"><b>${alarms.length}</b><span>alarm${alarms.length === 1 ? '' : 's'}</span></div>
      <div class="stat"><b>${first === null ? '–' : num(first, 2) + ' s'}</b><span>first alarm</span></div>
      <div class="stat"><b>${result.duration_s === null ? '–' : num(result.duration_s, 1) + ' s'}</b><span>video length (${num(result.fps, 1)} fps)</span></div>
      <div class="stat"><b>${result.people_tracked}</b><span>tracks seen</span></div>
      <div class="stat"><b>${result.config}</b><span>${esc(CFG_NAME[result.config])}</span></div>
      <div class="stat"><b>${result.detections_cached ? 'cached' : 'new'}</b><span>detections</span></div>
    </div>`;
    const p = result.params;
    const settings = `<p class="muted small">Thresholds: angle increase ${p.angle_increase}°, tilt ${p.tilt}°, angle change ${p.angle_change}°, movement ${p.movement} px${result.merge ? ' · alarms one second apart joined' : ''}. Ldev ${num(result.ldev_px, 2)} px.</p>`;
    const duration = Number(result.duration_s) || 0;
    const at = (t) => (duration ? Math.min(100, Math.max(0, (t / duration) * 100)) : 0);
    const player = result.video_url
      ? `<div class="player">
          <video id="result-video" controls preload="metadata" src="${esc(result.video_url)}"></video>
          <div class="timeline" aria-label="Timeline with the alarm times">
            ${alarms.map((a) => `<button type="button" class="mark" data-jump="${a.start_s}"
              style="left:${at(a.start_s)}%;width:${Math.max(0.8, at(a.end_s) - at(a.start_s))}%"
              title="Alarm ${a.index + 1}: ${num(a.start_s, 2)} s to ${num(a.end_s, 2)} s"
              aria-label="Alarm ${a.index + 1} from ${num(a.start_s, 2)} to ${num(a.end_s, 2)} seconds"></button>`).join('')}
            <span class="playhead" id="playhead"></span>
          </div>
          <p class="muted small">Red marks on the timeline show when an alarm was active. Click a mark or a Play button to jump there. The red banner in the video shows the same thing frame by frame.</p>
        </div>`
      : '<p class="notice">The annotated video could not be written on this computer, so only the alarm times are shown.</p>';
    const table = alarms.length
      ? `<table><thead><tr><th class="num">#</th><th class="num">Track</th><th class="num">Starts</th><th class="num">Ends</th><th class="num">Frames</th><th></th></tr></thead><tbody>
          ${alarms.map((a) => `<tr><td class="num">${a.index + 1}</td><td class="num">${a.track}</td>
          <td class="num">${num(a.start_s, 2)} s</td><td class="num">${num(a.end_s, 2)} s</td>
          <td class="num">${a.start_frame}–${a.end_frame}</td>
          <td>${result.video_url ? `<button type="button" class="link" data-jump="${a.start_s}">Play</button>` : ''}</td></tr>`).join('')}</tbody></table>`
      : '<p class="muted">No alarms with these settings.</p>';
    const thumbs = alarms.filter((a) => a.thumb).map((a) => `<figure>
        <img src="${a.thumb}" alt="Alarm ${a.index + 1}" loading="lazy">
        <figcaption>Alarm ${a.index + 1}: track ${a.track} at ${num(a.start_s, 2)} s</figcaption></figure>`).join('');
    $('#live-result').innerHTML = `<h2>Result</h2>
      <p class="muted small">${esc(result.video.split(':')[1])} · no ground truth for this clip, so the alarms are shown but not scored.</p>
      ${player}${stats}${settings}${table}
      ${thumbs ? `<h3 style="margin-top:16px">Alarm frames</h3><div class="thumbs">${thumbs}</div>` : ''}`;

    const video = document.getElementById('result-video');
    if (video) {
      const jump = (t) => { video.currentTime = Number(t); video.play().catch(() => {}); };
      document.querySelectorAll('#live-result [data-jump]').forEach((b) => b.addEventListener('click', () => jump(b.dataset.jump)));
      video.addEventListener('timeupdate', () => {
        const head = document.getElementById('playhead');
        if (head && video.duration) head.style.left = `${(video.currentTime / video.duration) * 100}%`;
      });
    }
  }

  function renderRuns() {
    if (!state.runs.length) {
      $('#runs-table').innerHTML = '<p class="muted">No runs yet.</p>';
      return;
    }
    const rows = state.runs.map((r, i) => {
      const p = r.params;
      const first = r.alarms.length ? `${num(r.alarms[0].start_s, 2)} s` : '–';
      return `<tr>
        <td class="num">${i + 1}</td>
        <td>${esc(r.video.split(':')[1])}</td>
        <td><span class="cfg-dot" style="background:${COLORS[r.config]}"></span>${r.config}</td>
        <td title="Angle increase / tilt / angle change / movement">${p.angle_increase} / ${p.tilt} / ${p.angle_change} / ${p.movement}</td>
        <td>${r.merge ? '1 s join' : 'None'}</td>
        <td class="num">${r.alarms.length}</td>
        <td class="num">${first}</td>
      </tr>`;
    }).join('');
    $('#runs-table').innerHTML = `<table><thead><tr>
      <th class="num">Run</th><th>Video</th><th>Config</th><th>Thresholds (°/°/°/px)</th><th>Merge</th><th class="num">Alarms</th><th class="num">First alarm</th>
    </tr></thead><tbody>${rows}</tbody></table>`;
  }

  async function runLive() {
    const video = $('#live-video').value;
    if (!video) { setLiveMessage('Choose or upload a video first.', true); return; }
    let params;
    try { params = readParams(); } catch (e) { setLiveMessage(e.message, true); return; }
    const button = $('#live-run');
    button.disabled = true;
    $('#live-progress').style.width = '0%';
    $('#live-progress-wrap').hidden = false;
    setLiveMessage('Starting…');
    try {
      const started = await api('/api/analyse', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ video, config: $('#live-config').value, params, merge: $('#live-merge').checked }),
      });
      const job = await waitForJob(started.job_id);
      renderLiveResult(job.result);
      state.runs.push(job.result);
      renderRuns();
      setLiveMessage(job.message);
    } catch (e) {
      setLiveMessage(e.message, true);
    } finally {
      button.disabled = !(state.status && state.status.live_ready);
    }
  }

  async function waitForJob(id) {
    for (;;) {
      const job = await api(`/api/jobs/${id}`);
      renderJobProgress(job);
      if (job.status === 'done') return job;
      if (job.status === 'error') throw new Error(job.error || 'The analysis failed');
      await new Promise((resolve) => setTimeout(resolve, 600));
    }
  }

  async function uploadVideo(file) {
    setLiveMessage(`Uploading ${file.name}…`);
    const res = await fetch(`/api/upload?name=${encodeURIComponent(file.name)}`, {
      method: 'POST', body: file, headers: { 'Content-Type': 'application/octet-stream' },
    });
    const body = await res.json();
    if (!res.ok) throw new Error(body.error || 'Upload failed');
    state.videos = (await api('/api/videos')).videos;
    renderVideos(body.id);
    setLiveMessage(`Uploaded ${file.name}. Choose Run.`);
  }

  // ------------------------------------------------------------------ navigation and start-up
  function showView(name) {
    document.querySelectorAll('.tab').forEach((t) => t.classList.toggle('active', t.dataset.view === name));
    document.querySelectorAll('.view').forEach((v) => v.classList.toggle('active', v.id === `view-${name}`));
    if (location.hash !== `#${name}`) history.replaceState(null, '', `#${name}`);
    if (name === 'compare') renderCompare();
    if (name === 'sweep') renderSweep();
    if (name === 'scenes') renderScenes();
    if (name === 'paired') renderPaired();
    if (name === 'results') renderResults();
  }

  function fillResultsControls() {
    const sel = $('#results-dataset');
    const datasets = [...new Set(state.scenarios.map((s) => s.dataset))];
    sel.innerHTML = datasets.map((d) => `<option>${esc(d)}</option>`).join('');
  }

  async function init() {
    const [status, scen, sweeps, tests, rob, vids] = await Promise.allSettled([
      api('/api/status'), api('/api/scenarios'), api('/api/sweeps'), api('/api/mcnemar'),
      api('/api/robustness'), api('/api/videos'),
    ]);
    const warnings = [];
    if (status.status === 'fulfilled') state.status = status.value; else warnings.push(status.reason.message);
    if (scen.status === 'fulfilled') state.scenarios = scen.value.scenarios; else warnings.push(scen.reason.message);
    if (sweeps.status === 'fulfilled') state.sweeps = sweeps.value.sweeps; else warnings.push(sweeps.reason.message);
    if (tests.status === 'fulfilled') state.tests = tests.value.tests; else warnings.push(tests.reason.message);
    if (rob.status === 'fulfilled') state.robustness = rob.value; else warnings.push(rob.reason.message);
    if (vids.status === 'fulfilled') state.videos = vids.value.videos; else warnings.push(vids.reason.message);

    renderStatus();
    fillResultsControls();
    buildPicker();
    buildLiveControls();
    renderVideos();
    renderRuns();
    if (warnings.length) {
      document.querySelector('main').prepend(el(`<div class="notice" role="alert">${warnings.map(esc).join('<br>')}</div>`));
    }

    document.querySelectorAll('.tab').forEach((t) => t.addEventListener('click', () => showView(t.dataset.view)));
    ['#results-dataset', '#results-merge'].forEach((id) => $(id).addEventListener('change', renderResults));
    ['#sweep-dataset', '#sweep-config', '#sweep-threshold'].forEach((id) => $(id).addEventListener('change', () => {
      if (id === '#sweep-dataset') { $('#sweep-config').innerHTML = ''; $('#sweep-threshold').innerHTML = ''; }
      renderSweep();
    }));
    $('#scenes-all').addEventListener('change', renderScenes);
    $('#live-run').addEventListener('click', runLive);
    $('#live-reset').addEventListener('click', resetParams);
    $('#live-upload').addEventListener('change', (ev) => {
      const file = ev.target.files && ev.target.files[0];
      if (file) uploadVideo(file).catch((e) => setLiveMessage(e.message, true));
      ev.target.value = '';
    });
    $('#runs-clear').addEventListener('click', () => { state.runs = []; renderRuns(); });

    const start = (location.hash || '#live').slice(1);
    showView(['live', 'results', 'compare', 'sweep', 'scenes', 'paired'].includes(start) ? start : 'live');
  }

  document.addEventListener('DOMContentLoaded', init);
})();
