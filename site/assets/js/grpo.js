/* Figure 10 — the V3.1 sampled GRPO objective, step by step, on ILLUSTRATIVE values.
   Formulae follow the report: behaviour μ = 0.6 π_old + 0.4 U8; 64 draws; leave-one-out advantage
   (reward minus mean of the other 63); loss = −mean[A_i π_θ(a_i)/μ(a_i)] + 0.025 KL(U8 ‖ π_θ).
   The update shown is a single illustrative logit-space step; real training updates LoRA weights with Adam (lr 2e-5). */
(function (L) {
  'use strict';
  const root = document.getElementById('grpo');
  if (!root) return;
  const $ = s => root.querySelector(s);
  const K = 8, G = 64;
  const C = { ink: '#1d1b18', mute: '#6f695f', base: '#8c857a', nom: '#4d6a86', man: '#a7771f', pos: '#3f6787', neg: '#a94e37', line: '#d9d2c3' };
  // Illustrative candidate roles and base preferences (the old policy leans toward ID 6, a sharp-but-fragile starter).
  const TYPES = { high: 'feasible · high tier', low: 'feasible · low tier', feas: 'feasible · no verified tier', infeas: 'nominally infeasible' };
  const cands = ['infeas', 'high', 'low', 'high', 'infeas', 'low', 'low', 'infeas'];
  const pref = [-0.4, 0.2, 0.1, 0.3, -0.2, 1.1, 0.0, -0.6];
  let certified = true, beta = 1.4, gap = 0.35, near = 0.3, arm = 'man', seed = 5, eta = 6;

  const softmax = z => { const m = Math.max(...z), e = z.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0); return e.map(v => v / s); };
  const fmt = (v, d) => (v >= 0 ? '' : '−') + Math.abs(v).toFixed(d == null ? 3 : d);

  function compute() {
    const z = pref.map(v => v * beta), pi = softmax(z);
    const mu = pi.map(p => 0.6 * p + 0.4 / K);
    const R = window.Lux.optics.rng(seed * 104729 + 7);
    const draws = Array.from({ length: G }, () => { let u = R(), a = 0; while (a < K - 1 && u >= mu[a]) { u -= mu[a]; a++; } return a; });
    const feasHigh = cands.filter(t => t === 'high').length, feasible = cands.filter(t => t !== 'infeas').length;
    const pHigh = feasible ? feasHigh / feasible : 0;
    const mag = Math.min(0.45, 1.25 * gap);
    const rnom = cands.map(t => (t === 'infeas' ? near : 1));
    const bonus = cands.map(t => (arm === 'man' && certified && t !== 'infeas' ? mag * ((t === 'high' ? 1 : 0) - pHigh) : 0));
    const r = rnom.map((v, i) => v + bonus[i]);
    const rs = draws.map(a => r[a]), sum = rs.reduce((a, b) => a + b, 0);
    const A = rs.map(v => v - (sum - v) / (G - 1));
    const w = pi.map((p, i) => p / mu[i]);
    // gradient of the loss w.r.t. logits at θ = θ_old
    const g = new Array(K).fill(0);
    draws.forEach((a, i) => { const c = A[i] / mu[a] * pi[a] / G; for (let k = 0; k < K; k++) g[k] -= c * ((a === k ? 1 : 0) - pi[k]); });
    for (let k = 0; k < K; k++) g[k] += 0.025 * (pi[k] - 1 / K);
    const piNew = softmax(z.map((v, k) => v - eta * g[k]));
    const count = new Array(K).fill(0); draws.forEach(a => count[a]++);
    const Aby = new Array(K).fill(null); draws.forEach((a, i) => (Aby[a] = A[i]));
    return { pi, mu, draws, rnom, bonus, r, A, Aby, w, piNew, count, pHigh, mag };
  }

  /* generic 8-bar SVG: series = [{v:[8], c, label}], diverging puts zero in the middle */
  function bars(series, o) {
    o = Object.assign({ W: chartW(), H: 170, max: null, min: 0, fmtv: v => v.toFixed(3), unit: '', labels: null, title: '' }, o);
    const pad = { l: 46, r: 8, t: 14, b: 30 }, iw = o.W - pad.l - pad.r, ih = o.H - pad.t - pad.b;
    const all = series.flatMap(s => s.v.filter(v => v != null));
    const max = o.max != null ? o.max : Math.max(...all, 1e-9), min = o.min != null ? Math.min(o.min, ...all) : Math.min(...all);
    const lo = Math.min(0, min), hi = Math.max(0, max), sy = v => pad.t + ih * (hi - v) / (hi - lo || 1);
    const bw = iw / K, n = series.length, sw = Math.min(26, (bw - 10) / n);
    let s = `<svg viewBox="0 0 ${o.W} ${o.H}" width="${o.W}" class="chart" role="img" aria-label="${o.title}">`;
    const ticks = niceTicks(lo, hi);
    ticks.forEach(t => (s += `<line x1="${pad.l}" x2="${o.W - pad.r}" y1="${sy(t)}" y2="${sy(t)}" class="gridline"/><text x="${pad.l - 6}" y="${sy(t) + 4}" text-anchor="end" class="tick">${o.fmtv(t, true)}</text>`));
    for (let k = 0; k < K; k++) {
      const cx = pad.l + bw * k + bw / 2;
      series.forEach((se, j) => {
        const v = se.v[k]; if (v == null) return;
        const x = cx - (n * sw) / 2 + j * sw, y0 = sy(0), y1 = sy(v);
        s += `<rect x="${x + 1}" y="${Math.min(y0, y1)}" width="${sw - 2}" height="${Math.max(0.8, Math.abs(y1 - y0))}" fill="${typeof se.c === 'function' ? se.c(v, k) : se.c}" ${se.o ? `fill-opacity="${se.o}"` : ''} data-tip="ID ${k + 1} · ${se.label}: <span class='mono'>${o.fmtv(v)}</span>"/>`;
      });
      s += `<text x="${cx}" y="${o.H - 12}" text-anchor="middle" class="tick">${o.labels ? o.labels[k] : (o.W < 480 ? '' : 'ID ') + (k + 1)}</text>`;
    }
    s += `<line x1="${pad.l}" x2="${o.W - pad.r}" y1="${sy(0)}" y2="${sy(0)}" class="axis"/></svg>`;
    return s;
  }
  function chartW() { const el = $('#g1'); return Math.round(Math.max(300, Math.min(760, (el && el.clientWidth) || 760))); }
  function niceTicks(lo, hi) {
    const span = hi - lo || 1, raw = span / 4, p = Math.pow(10, Math.floor(Math.log10(raw))), m = raw / p;
    const step = (m < 1.5 ? 1 : m < 3 ? 2 : m < 7 ? 5 : 10) * p, out = [];
    for (let t = Math.ceil(lo / step) * step; t <= hi + 1e-12; t += step) out.push(+t.toFixed(10));
    return out;
  }
  const legend = items => `<div class="legend" style="margin:2px 0 4px">${items.map(([c, t, sq]) => `<span><i class="sq" style="background:${c}"></i>${t}</span>`).join('')}</div>`;

  function render() {
    const d = compute();
    const pct = (v, t) => (t ? (v * 100).toFixed(0) + '%' : (v * 100).toFixed(1) + '%');
    $('#g1').innerHTML = bars([{ v: d.pi, c: C.nom, label: 'π_old' }], { fmtv: pct, title: 'Old policy probabilities over eight digits' });
    $('#g2').innerHTML = legend([[C.nom, 'π<sub>old</sub>'], [C.man, 'μ = 0.6 π<sub>old</sub> + 0.4 U₈']]) + bars([{ v: d.pi, c: C.nom, label: 'π_old' }, { v: d.mu, c: C.man, label: 'μ' }], { fmtv: pct, title: 'Behaviour mixture' });
    // 64 draws
    const role = a => !certified && cands[a] !== 'infeas' ? 'feas' : cands[a];
    const cell = a => { const t = role(a); return t === 'high' ? C.ink : t === 'low' ? '#8c857a' : t === 'feas' ? '#c9c2b4' : 'transparent'; };
    $('#g3').innerHTML = `<div style="display:grid;grid-template-columns:repeat(16,minmax(0,1fr));gap:3px;max-width:520px">${d.draws.map((a, i) => `<span data-tip="Draw ${i + 1}: ID ${a + 1} (${TYPES[role(a)]})" style="aspect-ratio:1;display:grid;place-items:center;font:11px var(--mono);border:1px solid ${cands[a] === 'infeas' ? C.neg : C.line};background:${cell(a)};color:${role(a) === 'high' ? '#f7f4ed' : C.ink}">${a + 1}</span>`).join('')}</div>
      <p class="small" style="margin:6px 0 0">Counts by ID: ${d.count.map((c, k) => `<span class="num">${k + 1}:${c}</span>`).join(' · ')}. Fill: black = high tier, grey = low tier, pale = feasible without tier, red outline = infeasible.</p>`;
    $('#g4').innerHTML = legend([[C.base, 'nominal reward r<sub>nom</sub>'], [C.man, 'certified tier bonus']]) + bars([{ v: d.rnom, c: C.base, label: 'r_nom' }, { v: d.bonus, c: C.man, label: 'tier bonus' }], { fmtv: (v, t) => (t ? v.toFixed(1) : fmt(v)), min: -0.2, title: 'Rewards per candidate' }) +
      `<p class="small" style="margin:4px 0 0">${!certified ? 'This pool has no verified tier cut. Both arms use nominal reward only.' : arm === 'man' ? `Bonus magnitude min(0.45, 1.25 × ${gap.toFixed(2)}) = <span class="num">${d.mag.toFixed(3)}</span>; feasible high-tier fraction = <span class="num">${d.pHigh.toFixed(2)}</span>.` : 'Nominal-only arm: no manufacturing bonus; all feasible starters tie at 1.'}</p>`;
    $('#g5').innerHTML = bars([{ v: d.Aby, c: v => (v >= 0 ? C.pos : C.neg), label: 'leave-one-out advantage' }], { fmtv: (v, t) => (t ? v.toFixed(2) : fmt(v)), min: null, title: 'Leave-one-out advantage by sampled ID' }) +
      `<p class="small" style="margin:4px 0 0">IDs not drawn in this group receive no direct advantage term. Group mean reward <span class="num">${(d.draws.reduce((a, k) => a + d.r[k], 0) / G).toFixed(3)}</span>.</p>`;
    $('#g6').innerHTML = bars([{ v: d.w, c: C.nom, label: 'π_old / μ' }], { fmtv: (v, t) => (t ? v.toFixed(1) : v.toFixed(3)), title: 'Importance ratio' }) +
      `<p class="small" style="margin:4px 0 0">Ratio π<sub>θ</sub>(a)/μ(a), evaluated at θ = θ<sub>old</sub>. Below 1 where the uniform component over-samples an action; above 1 where the policy is more peaked than μ.</p>`;
    $('#g7').innerHTML = legend([[C.nom, 'π<sub>old</sub>'], [C.man, 'π after one illustrative step']]) + bars([{ v: d.pi, c: C.nom, label: 'π_old' }, { v: d.piNew, c: C.man, label: 'π_new' }], { fmtv: pct, title: 'Policy before and after the illustrative update' }) +
      `<p class="small" style="margin:4px 0 0">Change in probability: ${d.piNew.map((p, k) => `<span class="num">${k + 1}:${fmt((p - d.pi[k]) * 100, 1)}</span>`).join(' · ')} percentage points.</p>`;
  }

  // controls
  const pool = $('#grpo-certified');
  function syncRoles() {
    const feasible = cands.filter(t => t !== 'infeas').length;
    pool.disabled = !certified && feasible < 2;
    $('#gs-gap').disabled = !certified;
    const roles = certified ? ['high', 'low', 'infeas'] : ['feas', 'infeas'];
    const selects = $('#grpo-cands').querySelectorAll('select');
    selects.forEach((select, k) => {
      const role = certified || cands[k] === 'infeas' ? cands[k] : 'feas';
      const lastInTier = certified && role !== 'infeas' && cands.filter(t => t === role).length === 1;
      select.innerHTML = roles.map(v => `<option value="${v}" ${v === role ? 'selected' : ''} ${lastInTier && v !== role ? 'disabled' : ''}>${TYPES[v]}</option>`).join('');
    });
  }
  $('#grpo-cands').innerHTML = cands.map((_, k) => `<div><label for="gc${k}">ID ${k + 1}</label><select id="gc${k}" data-k="${k}"></select></div>`).join('');
  $('#grpo-cands').addEventListener('change', e => {
    const k = e.target.dataset.k;
    if (k == null) return;
    cands[+k] = e.target.value === 'feas' ? 'low' : e.target.value;
    syncRoles();
    render();
  });
  pool.addEventListener('change', () => {
    certified = pool.checked;
    if (certified) {
      const feasible = cands.map((_, i) => i).filter(i => cands[i] !== 'infeas');
      feasible.forEach((i, j) => (cands[i] = j === 0 ? 'high' : 'low'));
    }
    syncRoles();
    render();
  });
  syncRoles();
  const bind = (id, set, show) => { const el = $(id); const out = el.parentElement.querySelector('output'); const f = () => { set(+el.value); out.textContent = show(+el.value); render(); }; el.addEventListener('input', f); out.textContent = show(+el.value); };
  let lastW = 0;
  new ResizeObserver(() => requestAnimationFrame(() => { const w = chartW(); if (Math.abs(w - lastW) > 4) { lastW = w; render(); } })).observe($('#g1'));
  bind('#gs-beta', v => (beta = v), v => '×' + v.toFixed(1));
  bind('#gs-gap', v => (gap = v), v => v.toFixed(2));
  bind('#gs-near', v => (near = v), v => v.toFixed(2));
  $('#grpo-arm').addEventListener('click', e => { const b = e.target.closest('button[data-arm]'); if (!b) return; arm = b.dataset.arm; [...$('#grpo-arm').children].forEach(c => c.setAttribute('aria-pressed', c === b)); render(); });
  $('#grpo-resample').addEventListener('click', () => { seed++; render(); });
  render();
})(window.Lux);
