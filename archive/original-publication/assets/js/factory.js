/* Figure 4 — illustrative manufacturing tolerance demonstration (browser tracer).
   The pass rule here (RMS spot ≤ 1.25 × nominal + 2 µm at three fields) is an educational proxy.
   It is NOT the research environment's Optiland MTF and nominal-feasibility grader. */
(function (L) {
  'use strict';
  const O = L.optics;
  const root = document.getElementById('factory');
  if (!root) return;
  const $ = s => root.querySelector(s);

  // lux_frontier/v2/optics.py: radius σ (fraction), thickness ±mm, gap ±mm, decenter σ mm, tilt ±deg, refocus travel ±mm, increment mm
  const PROFILES = {
    'precision-fixed': [0.00018, 0.003, 0.003, 0.002, 0.009, 0, 0.01],
    'standard-fixed': [0.0007, 0.01, 0.008, 0.007, 0.028, 0, 0.015],
    'standard-adjusted': [0.0007, 0.01, 0.008, 0.007, 0.028, 0.12, 0.015],
    'economy-adjusted': [0.0016, 0.018, 0.012, 0.018, 0.065, 0.16, 0.04]
  };
  const KEYS = ['radius', 'thick', 'gap', 'dec', 'tilt', 'travel'];
  const SL = {
    radius: { label: 'Radius error σ', max: 0.004, step: 0.00002, fmt: v => (v * 100).toFixed(3) + '%' },
    thick: { label: 'Centre thickness ±', max: 0.04, step: 0.001, fmt: v => (v * 1000).toFixed(0) + ' µm' },
    gap: { label: 'Air gap ±', max: 0.04, step: 0.001, fmt: v => (v * 1000).toFixed(0) + ' µm' },
    dec: { label: 'Decenter σ', max: 0.04, step: 0.001, fmt: v => (v * 1000).toFixed(0) + ' µm' },
    tilt: { label: 'Tilt ±', max: 0.15, step: 0.001, fmt: v => v.toFixed(3) + '°' },
    travel: { label: 'Sensor refocus ±', max: 0.3, step: 0.01, fmt: v => (v ? v.toFixed(2) + ' mm' : 'fixed') }
  };
  const FIELDS = [0, 14, 20];
  const NOMFANS = FIELDS.map(d => O.spotAt(O.bundle(O.NOM, d, 0.55, 15, O.ZF), O.ZF));
  const NOMSPOT = NOMFANS.map(O.rms);
  const LIMIT = NOMSPOT.map(v => v * 1.25 + 0.002);

  let profName = 'standard-fixed';
  let P = {}; let inc = 0.015;
  const on = { radius: true, thick: true, gap: true, dec: true, tilt: true, travel: true };
  let exag = 120, seed = 17, builds = [], sel = 0, running = false;

  function loadProfile(n) {
    profName = n; const a = PROFILES[n];
    KEYS.forEach((k, i) => (P[k] = a[i])); inc = a[6];
  }

  function gauss(R, s) { for (;;) { const u = R() || 1e-9, v = R(), x = Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); if (Math.abs(x) <= 3) return x * s; } }
  const uni = (R, b) => (2 * R() - 1) * b;
  function sample(R) {
    // always consume the same random numbers so toggling an error type isolates its effect (common random numbers)
    const dr = [0, 1, 2, 3, 4, 5].map(() => gauss(R, 1)), dt = [0, 1, 2].map(() => uni(R, 1)), dg = [0, 1].map(() => uni(R, 1));
    const dec = [0, 1, 2].map(() => gauss(R, 1)), tilt = [0, 1, 2].map(() => uni(R, 1));
    return { dr, dt, dg, dec, tilt };
  }
  function scaled(u, k) {
    k = k || 1;
    return {
      dr: u.dr.map(v => (on.radius ? v * P.radius * k : 0)),
      dt: u.dt.map(v => (on.thick ? v * P.thick * k : 0)),
      dg: u.dg.map(v => (on.gap ? v * P.gap * k : 0)),
      dec: u.dec.map(v => (on.dec ? v * P.dec * k : 0)),
      tilt: u.tilt.map(v => (on.tilt ? v * P.tilt * k * Math.PI / 180 : 0))
    };
  }
  function evaluate(u) {
    const err = scaled(u), sys = O.build(err);
    let z = O.ZF;
    const travel = on.travel ? P.travel : 0;
    if (travel > 0) {
      const ax = O.bundle(sys, 0, 0.55, 15, sys.img); let bv = Infinity;
      for (let s = -travel; s <= travel + 1e-9; s += inc) { const v = O.rms(O.spotAt(ax, O.ZF + s)); if (v < bv) { bv = v; z = O.ZF + s; } }
    }
    const fans = FIELDS.map(d => O.spotAt(O.bundle(sys, d, 0.55, 15, z), z));
    const spots = fans.map(f => (f.length < 12 ? Infinity : O.rms(f)));
    return { u, err, z, fans, spots, pass: spots.every((v, i) => v <= LIMIT[i]) };
  }

  /* ---------- controls ---------- */
  const profEl = $('#fac-prof'), slidersEl = $('#fac-sliders');
  function renderControls() {
    profEl.innerHTML = Object.keys(PROFILES).map(k => `<button type="button" data-p="${k}" aria-pressed="${k === profName}">${k}</button>`).join('') + `<button type="button" data-p="custom" aria-pressed="${profName === 'custom'}" disabled>custom</button>`;
    slidersEl.innerHTML = KEYS.map(k => `<div class="slider"><label class="chk"><input type="checkbox" data-on="${k}" ${on[k] ? 'checked' : ''}> ${SL[k].label}</label><input type="range" data-k="${k}" min="0" max="${SL[k].max}" step="${SL[k].step}" value="${P[k]}" aria-label="${SL[k].label}"><output>${SL[k].fmt(P[k])}</output></div>`).join('');
  }
  profEl.addEventListener('click', e => { const b = e.target.closest('button[data-p]'); if (!b || b.disabled || running) return; loadProfile(b.dataset.p); renderControls(); runBuilds(); });
  slidersEl.addEventListener('input', e => {
    const k = e.target.dataset.k;
    if (k) { P[k] = +e.target.value; e.target.nextElementSibling.textContent = SL[k].fmt(P[k]); profName = 'custom'; [...profEl.children].forEach(b => b.setAttribute('aria-pressed', b.dataset.p === 'custom')); }
  });
  slidersEl.addEventListener('change', e => {
    if (e.target.dataset.on) on[e.target.dataset.on] = e.target.checked;
    rescore();
  });
  $('#fac-exag').addEventListener('input', e => { exag = +e.target.value; $('#fac-exag-out').textContent = '×' + exag; drawSel(); });
  $('#fac-run').addEventListener('click', () => { seed++; runBuilds(); });
  $('#fac-grid').addEventListener('click', e => { const i = [...$('#fac-grid').children].indexOf(e.target); if (i >= 0 && builds[i]) { sel = i; drawSel(); } });

  /* ---------- drawing ---------- */
  const cv = $('#fac-canvas');
  function drawSel() {
    const b = builds[sel]; if (!b) return;
    [...$('#fac-grid').children].forEach((c, i) => (c.style.outline = i === sel ? '2px solid var(--gold)' : ''));
    const [x, W, H] = O.setupCanvas(cv);
    const ink = O.cssVar('--ink'), mute = O.cssVar('--mute'), gold = O.cssVar('--gold'), neg = O.cssVar('--neg');
    const z0 = -3, z1 = O.ZF + 4;
    const s = Math.min((W - 30) / (z1 - z0), (H - 46) / 24), ox = (W - (z1 - z0) * s) / 2, X = z => ox + (z - z0) * s, Y = y => H / 2 + 4 - y * s;
    x.clearRect(0, 0, W, H);
    x.strokeStyle = O.cssVar('--line'); x.setLineDash([6, 4, 1, 4]); x.beginPath(); x.moveTo(X(z0), Y(0)); x.lineTo(X(z1), Y(0)); x.stroke(); x.setLineDash([]);
    const big = O.build(scaled(b.u, exag));
    const zSens = O.ZF + (b.z - O.ZF) * Math.min(exag, 25);
    // nominal: dashed
    for (let e = 0; e < 3; e++) { O.polyPath(x, O.elementPath(O.NOM.S, e, X, Y)); x.setLineDash([4, 3]); x.strokeStyle = mute; x.lineWidth = 1; x.stroke(); x.setLineDash([]); }
    x.setLineDash([4, 3]); x.strokeStyle = mute; x.beginPath(); x.moveTo(X(O.ZF), Y(11)); x.lineTo(X(O.ZF), Y(-11)); x.stroke(); x.setLineDash([]);
    // perturbed: solid
    for (let e = 0; e < 3; e++) { O.polyPath(x, O.elementPath(big.S, e, X, Y)); x.fillStyle = 'rgba(77,106,134,0.09)'; x.fill(); x.strokeStyle = ink; x.lineWidth = 1.4; x.stroke(); }
    const rays = O.bundle(big, 0, 0.55, 9, zSens);
    for (const r of rays) { x.beginPath(); r.pts.forEach(([z, y], i) => (i ? x.lineTo(X(z), Y(y)) : x.moveTo(X(z), Y(y)))); x.strokeStyle = O.cssVar('--ray-0'); x.globalAlpha = 0.45; x.lineWidth = 0.9; x.stroke(); x.globalAlpha = 1; }
    x.strokeStyle = gold; x.lineWidth = 2.4; x.beginPath(); x.moveTo(X(zSens), Y(11)); x.lineTo(X(zSens), Y(-11)); x.stroke();
    const f = '500 12px "Source Sans 3", sans-serif';
    O.label(x, `build ${sel + 1} of 64 · ${b.pass ? 'passes' : 'fails'} proxy rule`, 10, 16, b.pass ? ink : neg, 'left', f);
    O.label(x, `errors ×${exag}`, W - 10, W > 520 ? 16 : 34, mute, 'right', f);
    O.label(x, `sensor ${b.z === O.ZF ? 'fixed (no refocus)' : 'refocused ' + ((b.z - O.ZF) * 1000).toFixed(0) + ' µm'}${b.z !== O.ZF && exag > 25 ? ' (shift drawn ×25)' : ''}`, Math.min(X(zSens) + 40, W - 10), Y(-11) + 16, gold, 'right', f);
    O.label(x, 'dashed: nominal · solid: this build', 10, H - 8, mute, 'left', f);
    // fans
    FIELDS.forEach((d, i) => {
      const c2 = $('#fan' + i); const [c, w, h] = O.setupCanvas(c2); c.clearRect(0, 0, w, h);
      const span = 0.06;
      c.strokeStyle = O.cssVar('--line'); c.lineWidth = 1; c.beginPath(); c.moveTo(8, h / 2); c.lineTo(w - 8, h / 2); c.moveTo(w / 2, 8); c.lineTo(w / 2, h - 8); c.stroke();
      const mid = fan => { const m = fan.find(q => Math.abs(q.p) < 1e-6); return m ? m.y : fan.reduce((a, q) => a + q.y, 0) / fan.length; };
      for (const [fan, dash, col, lw] of [[NOMFANS[i], [3, 3], mute, 1], [b.fans[i], [], b.spots[i] <= LIMIT[i] ? ink : neg, 1.8]]) {
        if (!fan.length) continue; const m = mid(fan);
        c.setLineDash(dash); c.strokeStyle = col; c.lineWidth = lw; c.beginPath();
        fan.forEach((q, j) => { const px = w / 2 + q.p * (w / 2 - 12), py = h / 2 - Math.max(-1, Math.min(1, (q.y - m) / span)) * (h / 2 - 12); j ? c.lineTo(px, py) : c.moveTo(px, py); });
        c.stroke(); c.setLineDash([]);
      }
      c.font = '11px "JetBrains Mono", monospace'; c.fillStyle = mute; c.textAlign = 'left'; c.fillText('±60 µm', 10, 16); c.textAlign = 'right'; c.fillText('pupil →', w - 10, h - 8);
      $('#fl' + i).textContent = `${d}° · RMS ${isFinite(b.spots[i]) ? (b.spots[i] * 1000).toFixed(1) : '—'} / ${(LIMIT[i] * 1000).toFixed(1)} µm`;
    });
    // error table for this build
    const e = b.err, um = v => (v * 1000).toFixed(1), fx = (v, d) => v.toFixed(d);
    $('#fac-errs').innerHTML = `<thead><tr><th>Error</th><th class="n">L1</th><th class="n">L2</th><th class="n">L3</th></tr></thead><tbody>
      <tr><td>Radius, front / rear (%)</td>${[0, 1, 2].map(k => `<td class="n">${fx(e.dr[2 * k] * 100, 3)} / ${fx(e.dr[2 * k + 1] * 100, 3)}</td>`).join('')}</tr>
      <tr><td>Centre thickness (µm)</td>${e.dt.map(v => `<td class="n">${um(v)}</td>`).join('')}</tr>
      <tr><td>Air gap after (µm)</td><td class="n">${um(e.dg[0])}</td><td class="n">${um(e.dg[1])}</td><td class="n">—</td></tr>
      <tr><td>Decenter (µm)</td>${e.dec.map(v => `<td class="n">${um(v)}</td>`).join('')}</tr>
      <tr><td>Tilt (°)</td>${e.tilt.map(v => `<td class="n">${fx(v * 180 / Math.PI, 4)}</td>`).join('')}</tr>
      <tr><td>Sensor refocus (µm)</td><td class="n" colspan="3">${b.z === O.ZF ? 'none' : um(b.z - O.ZF)}</td></tr></tbody>`;
  }

  function summary() {
    const n = builds.length, pass = builds.filter(b => b.pass).length;
    $('#fac-yield').textContent = n ? (100 * pass / n).toFixed(1) + '%' : '—';
    $('#fac-count').textContent = `${pass} of ${n} illustrative browser builds pass the proxy rule`;
  }
  let uDraws = [];
  function rescore() {
    if (running) return;
    builds = uDraws.map(evaluate);
    [...$('#fac-grid').children].forEach((c, i) => (c.className = builds[i] ? (builds[i].pass ? 'p' : 'f') : ''));
    summary(); drawSel();
  }
  function runBuilds() {
    if (running) return; running = true;
    const R = O.rng(seed * 7919); uDraws = Array.from({ length: 64 }, () => sample(R));
    builds = []; sel = 0;
    const cells = [...$('#fac-grid').children]; cells.forEach(c => (c.className = ''));
    $('#fac-run').disabled = true;
    let i = 0;
    const step = () => {
      const n = L.reduceMotion ? 64 : 4;
      for (let k = 0; k < n && i < 64; k++, i++) { builds.push(evaluate(uDraws[i])); cells[i].className = builds[i].pass ? 'p' : 'f'; sel = i; }
      summary(); drawSel();
      if (i < 64) setTimeout(step, 30); else { running = false; $('#fac-run').disabled = false; }
    };
    step();
  }

  /* ---------- glossary of error types ---------- */
  function gloss() {
    const w = 120, h = 66, cx = 50, cy = 33;
    const lens = (dx, dy, rot, r1, ct, dash) => {
      const a = 22, s1 = r1, t = ct;
      const path = `M${-t / 2 + 2} ${-a} Q${-t / 2 - s1} 0 ${-t / 2 + 2} ${a} L${t / 2 - 2} ${a} Q${t / 2 + s1} 0 ${t / 2 - 2} ${-a} Z`;
      return `<path d="${path}" transform="translate(${cx + dx} ${cy + dy}) rotate(${rot})" fill="${dash ? 'none' : 'rgba(77,106,134,.12)'}" stroke="${dash ? '#6f695f' : '#1d1b18'}" stroke-width="1.2" ${dash ? 'stroke-dasharray="3 2"' : ''}/>`;
    };
    const axis = `<line x1="4" x2="${w - 4}" y1="${cy}" y2="${cy}" stroke="#d9d2c3" stroke-dasharray="4 3"/>`;
    const items = [
      ['Radius error', 'Surface curvature differs from design (fractional, normal σ).', lens(0, 0, 0, 7, 14, 1) + lens(0, 0, 0, 12, 14)],
      ['Centre-thickness error', 'Glass between vertices is thicker or thinner (uniform ±).', lens(0, 0, 0, 7, 14, 1) + lens(0, 0, 0, 7, 20)],
      ['Air-gap error', 'Spacing between elements changes (uniform ±).', `<g transform="translate(-18 0)">${lens(0, 0, 0, 6, 12, 1)}${lens(0, 0, 0, 6, 12)}</g><g transform="translate(18 0)">${lens(0, 0, 0, 6, 12, 1)}${lens(9, 0, 0, 6, 12)}</g><line x1="${cx - 4}" x2="${cx + 23}" y1="${cy + 28}" y2="${cy + 28}" stroke="#9a7428"/>`],
      ['Decenter', 'Element shifted off the optical axis (normal σ).', lens(0, 0, 0, 7, 14, 1) + lens(0, -6, 0, 7, 14)],
      ['Tilt', 'Element rotated about its front vertex (uniform ±).', lens(0, 0, 0, 7, 14, 1) + lens(0, 0, 9, 7, 14)],
      ['Sensor refocus', 'Adjusted profiles move the sensor within a fixed travel and step to recover focus.', `${lens(-18, 0, 0, 7, 14)}<line x1="${cx + 30}" x2="${cx + 30}" y1="10" y2="56" stroke="#6f695f" stroke-dasharray="3 2"/><line x1="${cx + 40}" x2="${cx + 40}" y1="10" y2="56" stroke="#9a7428" stroke-width="2"/><path d="M${cx + 31} 60 L${cx + 39} 60" stroke="#9a7428" marker-end="url(#factory-focus-arrow)"/>`]
    ];
    $('#fac-gloss').innerHTML = items.map(([t, d, g], i) => `<div><svg viewBox="0 0 ${w} ${h}" aria-hidden="true">${i === items.length - 1 ? `<defs><marker id="factory-focus-arrow" viewBox="0 0 6 6" refX="5" refY="3" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0L6 3L0 6Z" fill="#9a7428"/></marker></defs>` : ''}${axis}${g}</svg><b>${t}</b>${d}</div>`).join('');
  }

  $('#fac-grid').innerHTML = '<i></i>'.repeat(64);
  loadProfile(profName); renderControls(); gloss();
  new ResizeObserver(() => requestAnimationFrame(drawSel)).observe(cv);
  runBuilds();
})(window.Lux);
