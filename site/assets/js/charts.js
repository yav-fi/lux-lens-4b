/* Results charts. Every number below is transcribed from TECHNICAL_REPORT.md (§f, §h); nothing is interpolated.
   Each chart is rendered at its container's width (clamped), so text stays at its designed size on any screen. */
(function (L) {
  'use strict';
  const C = { base: '#8c857a', nom: '#4d6a86', man: '#a7771f', eng: '#bfb7a8', heur: '#5e5850', pos: '#3f6787', neg: '#a94e37', ink: '#1d1b18', mute: '#6f695f', line: '#d9d2c3' };
  const pct = v => v.toFixed(2) + '%';
  const sgn = (v, d) => (v > 0 ? '+' : v < 0 ? '−' : '') + Math.abs(v).toFixed(d == null ? 2 : d);
  const esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/"/g, '&quot;');
  const hatch = id => `<defs><pattern id="${id}" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="6" height="6" fill="#f7f4ed"/><line x1="0" y1="0" x2="0" y2="6" stroke="#8c857a" stroke-width="2"/></pattern></defs>`;
  const svgOpen = (W, H, aria) => `<svg viewBox="0 0 ${W} ${H}" width="${W}" class="chart" role="img" aria-label="${esc(aria || '')}">`;

  // Greedy word wrap by approximate character budget (13px sans ≈ 6.5px per char).
  function wrap(text, px, fs) {
    const max = Math.max(6, Math.floor(px / ((fs || 13) * 0.5))), words = String(text).split(' '), lines = [];
    let cur = '';
    words.forEach(w => { if ((cur + ' ' + w).trim().length > max && cur) { lines.push(cur); cur = w; } else cur = (cur + ' ' + w).trim(); });
    if (cur) lines.push(cur);
    return lines;
  }
  function label(x, yMid, text, px, attrs, fs) {
    const lines = wrap(text, px, fs), lh = (fs || 13) + 2, y0 = yMid - ((lines.length - 1) * lh) / 2 + 4.5;
    return `<text x="${x}" y="${y0}" text-anchor="end" class="lab" ${attrs || ''}>${lines.map((l, i) => `<tspan x="${x}" dy="${i ? lh : 0}">${esc(l)}</tspan>`).join('')}</text>`;
  }

  /* Horizontal bars on a zero-based axis. rows: {k, v, c, tip, pattern, bold} */
  function hbars(W, rows, o) {
    o = Object.assign({ max: 100, ticks: [0, 25, 50, 75, 100], labelW: 170, fmt: pct, bh: 20, gap: 10, axisLabel: '' }, o);
    const lw = Math.min(o.labelW, W * 0.38), x0 = lw + 10, x1 = W - 62;
    const rh = rows.map(r => Math.max(o.bh + o.gap, wrap(r.k, lw).length * 15 + 8));
    const pad = { t: 8, b: 34 }, H = pad.t + rh.reduce((a, b) => a + b, 0) + pad.b, sx = v => x0 + (x1 - x0) * v / o.max;
    const hatchId = 'hatch-' + o.aria.toLowerCase().replace(/[^a-z0-9]+/g, '-');
    let s = svgOpen(W, H, o.aria) + hatch(hatchId), y = pad.t;
    o.ticks.forEach(t => (s += `<line x1="${sx(t)}" x2="${sx(t)}" y1="${pad.t - 4}" y2="${H - pad.b + 4}" class="gridline"/><text x="${sx(t)}" y="${H - pad.b + 18}" text-anchor="middle" class="tick">${t}</text>`));
    rows.forEach((r, i) => {
      const yb = y + (rh[i] - o.bh) / 2;
      s += label(x0 - 10, yb + o.bh / 2, r.k, lw, r.bold ? 'font-weight="600"' : '');
      s += `<rect x="${x0}" y="${yb}" width="${Math.max(0, sx(r.v) - x0)}" height="${o.bh}" fill="${r.pattern ? `url(#${hatchId})` : r.c}" ${r.pattern ? `stroke="${C.base}"` : ''} data-tip="${esc(r.tip || r.k + ': ' + o.fmt(r.v))}"/>`;
      s += `<text x="${sx(r.v) + 6}" y="${yb + o.bh / 2 + 4.5}" class="val">${o.fmt(r.v)}</text>`;
      y += rh[i];
    });
    s += `<line x1="${x0}" x2="${x0}" y1="${pad.t - 4}" y2="${H - pad.b + 4}" class="axis"/><text x="${x1}" y="${H - 2}" text-anchor="end" class="note">${esc(o.axisLabel)}</text></svg>`;
    return s;
  }

  /* Diverging bars around zero. rows: {k, v, group?, total?, tip} */
  function diverging(W, rows, o) {
    o = Object.assign({ min: -8, max: 12, ticks: [-8, -4, 0, 4, 8, 12], labelW: 230, bh: 18, gap: 9, axisLabel: 'percentage points' }, o);
    const lw = Math.min(o.labelW, W * 0.4), x0 = lw + 12, x1 = W - 52, sx = v => x0 + (x1 - x0) * (v - o.min) / (o.max - o.min);
    let y = 8; const items = [];
    rows.forEach(r => {
      if (r.group) { const gl = wrap(r.group, W - 10, 13); items.push({ g: gl, y: y + 14 }); y += 12 + gl.length * 15; return; }
      const h = Math.max(o.bh + o.gap, wrap(r.k, lw).length * 15 + 6);
      items.push(Object.assign({ y: y + (h - o.bh) / 2 }, r)); y += h;
    });
    const H = y + 34;
    let s = svgOpen(W, H, o.aria);
    o.ticks.forEach(t => (s += `<line x1="${sx(t)}" x2="${sx(t)}" y1="4" y2="${H - 30}" class="gridline"/><text x="${sx(t)}" y="${H - 14}" text-anchor="middle" class="tick">${sgn(t, 0) || '0'}</text>`));
    items.forEach(it => {
      if (it.g) { s += `<text x="0" y="${it.y}" class="lab" font-weight="600" fill="#4a463f">${it.g.map((l, i) => `<tspan x="0" dy="${i ? 15 : 0}">${esc(l)}</tspan>`).join('')}</text>`; return; }
      const a = sx(Math.min(0, it.v)), b = sx(Math.max(0, it.v)), col = it.v >= 0 ? C.pos : C.neg;
      s += label(x0 - 10, it.y + o.bh / 2, it.k, lw, it.bold ? 'font-weight="600"' : '');
      s += `<rect x="${a}" y="${it.y}" width="${Math.max(1, b - a)}" height="${o.bh}" fill="${it.total ? 'none' : col}" ${it.total ? `stroke="${col}" stroke-width="1.6"` : ''} data-tip="${esc(it.tip || it.k + ': ' + sgn(it.v) + ' pp')}"/>`;
      s += `<text x="${it.v >= 0 ? b + 5 : a - 5}" y="${it.y + o.bh / 2 + 4.5}" text-anchor="${it.v >= 0 ? 'start' : 'end'}" class="val">${sgn(it.v)}</text>`;
    });
    s += `<line x1="${sx(0)}" x2="${sx(0)}" y1="4" y2="${H - 30}" stroke="${C.ink}" stroke-width="1.2"/><text x="${x1}" y="${H - 1}" text-anchor="end" class="note">${esc(o.axisLabel)}</text></svg>`;
    return s;
  }

  /* ---------- chart definitions: id -> [maxWidth, render(W)] ---------- */
  const CHARTS = {};

  // 1. Overall three-arm results (§h)
  const ARMS = [['Untouched Qwen', C.base], ['Nominal-only RL', C.nom], ['Manufacturing-aware RL', C.man]];
  const small = (vals, label) => W => hbars(W, ARMS.map(([k, c], i) => ({ k, v: vals[i], c, bold: i === 2, tip: `${k} · ${label}: ${pct(vals[i])}` })), { labelW: 150, aria: label, axisLabel: label + ' (%)' });
  CHARTS['ch-yield'] = [420, small([78.43, 82.19, 83.97], 'Unrestricted simulated yield')];
  CHARTS['ch-json'] = [420, small([95.23, 99.89, 99.78], 'JSON validity')];
  CHARTS['ch-feas'] = [420, small([89.50, 92.27, 92.80], 'Nominally feasible per attempt')];

  // 2. Engineering baselines on V3.1 confirmation
  const BASE = [
    ['Maximum initial clearance', 65.80, C.eng], ['Uniform random', 69.23, C.eng], ['Untouched Qwen', 78.43, C.base],
    ['Nominal-only RL', 82.19, C.nom], ['Manufacturing-aware RL', 83.97, C.man], ['Physics heuristic', 85.81, C.heur],
    ['Same-draw oracle (optimistic ceiling)', 98.49, null]
  ];
  CHARTS['ch-baselines'] = [960, W => hbars(W, BASE.map(([k, v, c]) => ({ k, v, c, pattern: !c, bold: k.startsWith('Manufacturing'), tip: `${k}: ${pct(v)}${k.startsWith('Manufacturing') ? '' : ' · manufacturing-aware minus comparator ' + sgn(83.97 - v) + ' pp'}` })), { labelW: 270, aria: 'Simulated yield of engineering controls and model arms on the V3.1 confirmation panel', axisLabel: 'unrestricted simulated manufacturing yield (%), zero-based' })];

  // 3. Confidence-interval (forest) plot; narrow screens stack labels above each interval
  CHARTS['ch-ci'] = [960, W => {
    const rows = [
      { k: 'vs nominal-only RL', sub: 'primary · p = 0.04580', v: 1.78, lo: 0.56, hi: 3.08 },
      { k: 'vs untouched Qwen', sub: 'primary · p = 0.00052 · +7.07% relative', v: 5.54, lo: 3.77, hi: 7.28 },
      { k: 'vs nominal, coarser grouping', sub: 'sensitivity · 21 groups · p = 0.01324', v: 2.24, lo: 0.64, hi: 4.02, sens: true }
    ];
    const narrow = W < 620, min = -2, max = 12;
    const x0 = narrow ? 12 : Math.min(300, W * 0.36), x1 = W - (narrow ? 16 : 40), sx = v => x0 + (x1 - x0) * (v - min) / (max - min);
    const rh = narrow ? 82 : 50, top = 34, H = top + rows.length * rh + 46;
    const halo = 'style="paint-order:stroke;stroke:#f7f4ed;stroke-width:4px"';
    let s = svgOpen(W, H, 'Manufacturing-aware RL gain in percentage points with 95% confidence intervals');
    for (let t = min; t <= max; t += 2) s += `<line x1="${sx(t)}" x2="${sx(t)}" y1="22" y2="${H - 40}" class="gridline"/><text x="${sx(t)}" y="${H - 24}" text-anchor="middle" class="tick">${sgn(t, 0) || '0'}</text>`;
    s += `<line x1="${sx(0)}" x2="${sx(0)}" y1="16" y2="${H - 40}" stroke="${C.ink}" stroke-width="1.4"/><text x="${sx(0)}" y="12" text-anchor="middle" class="note">no effect</text>`;
    [5, 10].forEach(t => (s += `<line x1="${sx(t)}" x2="${sx(t)}" y1="16" y2="${H - 40}" stroke="${C.neg}" stroke-dasharray="3 3"/><text x="${sx(t)}" y="12" text-anchor="middle" class="note" fill="${C.neg}">${narrow ? '+' + t + ' target' : 'internal +' + t + ' target'}</text>`));
    rows.forEach((r, i) => {
      const y = top + i * rh + (narrow ? 50 : 6);
      if (r.sens) s += `<line x1="0" x2="${W}" y1="${top + i * rh - 6}" y2="${top + i * rh - 6}" stroke="${C.line}"/>`;
      if (narrow) s += `<text x="${x0}" y="${y - 30}" class="lab" ${r.sens ? 'fill="#4a463f"' : 'font-weight="600"'} ${halo}>${r.k}</text><text x="${x0}" y="${y - 15}" class="note" ${halo}>${sgn(r.v)} [${r.lo.toFixed(2)}, ${r.hi.toFixed(2)}] · ${r.sub}</text>`;
      else s += `<text x="${x0 - 14}" y="${y + 4}" text-anchor="end" class="lab" ${r.sens ? 'fill="#4a463f"' : 'font-weight="600"'}>${r.k}</text><text x="${x0 - 14}" y="${y + 20}" text-anchor="end" class="note">${r.sub}</text>`;
      s += `<line x1="${sx(r.lo)}" x2="${sx(r.hi)}" y1="${y}" y2="${y}" stroke="${C.ink}" stroke-width="1.6"/><line x1="${sx(r.lo)}" x2="${sx(r.lo)}" y1="${y - 6}" y2="${y + 6}" stroke="${C.ink}" stroke-width="1.4"/><line x1="${sx(r.hi)}" x2="${sx(r.hi)}" y1="${y - 6}" y2="${y + 6}" stroke="${C.ink}" stroke-width="1.4"/>`;
      s += `<rect x="${sx(r.v) - 6}" y="${y - 6}" width="12" height="12" fill="${r.sens ? '#f7f4ed' : C.man}" stroke="${C.ink}" data-tip="${r.k}: ${sgn(r.v)} pp, 95% CI [${r.lo}, ${r.hi}]"/>`;
      if (!narrow) s += `<text x="${sx(r.hi) + 8}" y="${y + 4}" class="val">${sgn(r.v)} [${r.lo.toFixed(2)}, ${r.hi.toFixed(2)}]</text>`;
    });
    s += `<text x="${x1}" y="${H - 4}" text-anchor="end" class="note">${narrow ? 'gain, percentage points (95% CI)' : 'manufacturing-aware RL minus comparator, percentage points (95% CI)'}</text></svg>`;
    return s;
  }];

  // 4. Mechanisms: gain vs nominal
  const MECH = [
    ['Representative subset (48 briefs)', 91.12, 92.31, 94.37, 2.06], ['Shape challenges', 79.10, 85.39, 87.15, 1.76], ['Alignment challenges', 69.82, 80.59, 91.06, 10.47],
    ['Clearance-disagreement challenges', 41.94, 44.13, 37.07, -7.06], ['Profile-reversal challenges', 72.05, 78.14, 78.97, 0.83],
    ['Shape, full stratum', 85.28, 88.74, 90.45, 1.71], ['Alignment, full stratum', 79.60, 87.04, 93.07, 6.03],
    ['Clearance disagreement, full stratum', 67.15, 67.54, 66.30, -1.24], ['Profile reversal, full stratum', 81.67, 85.44, 86.06, 0.62]
  ];
  const mrow = m => ({ k: m[0], v: m[4], tip: `${m[0]} — base ${pct(m[1])}, nominal ${pct(m[2])}, manufacturing ${pct(m[3])}; gain vs nominal ${sgn(m[4])} pp` });
  CHARTS['ch-mech'] = [960, W => diverging(W, [{ group: 'Representative and challenge subsets' }, ...MECH.slice(0, 5).map(mrow), { group: 'Full strata' }, ...MECH.slice(5).map(mrow),
    { group: 'Leave-one-challenge-stratum-out (overall gain vs nominal)' },
    { k: 'without shape', v: 1.77 }, { k: 'without alignment', v: 0.67 }, { k: 'without disagreement', v: 3.24 }, { k: 'without reversal', v: 1.73 }],
  { labelW: 300, min: -10, max: 12, ticks: [-10, -5, 0, 5, 10], aria: 'Manufacturing-aware gain versus nominal-only by mechanism, percentage points', axisLabel: W < 620 ? 'manufacturing minus nominal, pp' : 'manufacturing-aware minus nominal-only RL, percentage points (descriptive)' })];

  // 5. Checkpoint calibration (grouped zero-based bars) + clearance-conditional dot plot
  const CK = [[32, 92.97, 95.57, 94.27, 97.76], [48, 83.33, 95.57, 89.45, 98.23], [64, 87.18, 76.00, 81.59, 96.97]];
  CHARTS['ch-ckpt'] = [560, W => {
    const S = [['Nominal calibration', C.nom, 1], ['Manufacturing calibration', C.man, 2], ['Pooled calibration', C.heur, 3]];
    const H = 270, x0 = 40, x1 = W - 6, y0 = 22, y1 = H - 44, sy = v => y1 - (y1 - y0) * v / 100, gw = (x1 - x0) / 3, bw = Math.min(34, (gw - 18) / 3);
    let s = svgOpen(W, H, 'Calibration yield at matched updates 32, 48 and 64');
    [0, 25, 50, 75, 100].forEach(t => (s += `<line x1="${x0}" x2="${x1}" y1="${sy(t)}" y2="${sy(t)}" class="gridline"/><text x="${x0 - 6}" y="${sy(t) + 4}" text-anchor="end" class="tick">${t}</text>`));
    CK.forEach((d, g) => {
      const cx = x0 + gw * g + gw / 2;
      if (d[0] === 32) s += `<rect x="${cx - gw / 2 + 4}" y="${y0 - 16}" width="${gw - 8}" height="${y1 - y0 + 16}" fill="none" stroke="${C.man}" stroke-dasharray="3 3"/><text x="${cx}" y="${y0 - 4}" text-anchor="middle" class="note" fill="${C.man}">selected</text>`;
      S.forEach(([k, c, j], i) => {
        const x = cx - 1.5 * bw + i * bw;
        s += `<rect x="${x + 1}" y="${sy(d[j])}" width="${bw - 2}" height="${y1 - sy(d[j])}" fill="${c}" data-tip="Update ${d[0]} · ${k}: ${pct(d[j])}"/><text x="${x + bw / 2}" y="${sy(d[j]) - 4}" text-anchor="middle" class="val" font-size="10">${d[j].toFixed(1)}</text>`;
      });
      s += `<text x="${cx}" y="${y1 + 18}" text-anchor="middle" class="lab">update ${d[0]}</text>`;
    });
    return s + `<line x1="${x0}" x2="${x1}" y1="${y1}" y2="${y1}" class="axis"/><text x="${x0}" y="${H - 4}" class="note">calibration yield (%), zero-based</text></svg>`;
  }];
  CHARTS['ch-clear'] = [380, W => {
    const H = 270, a = 95, b = 99, X0 = 70, X1 = W - 16, sx = v => X0 + (X1 - X0) * (v - a) / (b - a);
    let t = svgOpen(W, H, 'Manufacturing-arm clearance-conditional yield by update with the 96.4249% guard');
    [95, 96, 97, 98, 99].forEach(v => (t += `<line x1="${sx(v)}" x2="${sx(v)}" y1="30" y2="${H - 60}" class="gridline"/><text x="${sx(v)}" y="${H - 44}" text-anchor="middle" class="tick">${v}</text>`));
    t += `<line x1="${sx(96.4249)}" x2="${sx(96.4249)}" y1="22" y2="${H - 60}" stroke="${C.neg}" stroke-dasharray="3 3"/><text x="${sx(96.4249)}" y="16" text-anchor="middle" class="note" fill="${C.neg}">guard ≥96.4249%</text>`;
    CK.forEach((d, i) => { const y = 60 + i * 56; t += `<text x="${X0 - 10}" y="${y + 4}" text-anchor="end" class="lab">update ${d[0]}</text><circle cx="${sx(d[4])}" cy="${y}" r="6" fill="${C.man}" stroke="#f7f4ed" stroke-width="2" data-tip="Update ${d[0]} · manufacturing clearance conditional: ${pct(d[4])}"/><text x="${sx(d[4])}" y="${y - 11}" text-anchor="middle" class="val">${d[4].toFixed(2)}</text>`; });
    return t + `<text x="${X1}" y="${H - 26}" text-anchor="end" class="note">clearance-conditional yield (%)</text><text x="${X1}" y="${H - 12}" text-anchor="end" class="note">dot plot; axis does not start at zero</text></svg>`;
  }];

  // 6. Decomposition
  const dec = (rows, title) => W => diverging(W, rows.map(([k, v, tot]) => ({ k, v, total: tot, bold: tot })), { labelW: 170, min: -3, max: 6.5, ticks: [-2, 0, 2, 4, 6], aria: title, axisLabel: 'percentage points' });
  CHARTS['ch-dec-nom'] = [520, dec([['Formatting', -0.09], ['Feasibility given validity', 0.56], ['Yield among feasible', 1.31], ['Total', 1.78, true]], 'Manufacturing vs nominal decomposition')];
  CHARTS['ch-dec-base'] = [520, dec([['Formatting', 3.79], ['Feasibility given validity', -0.86], ['Yield among feasible', 2.61], ['Total', 5.54, true]], 'Manufacturing vs base decomposition')];

  // 7. Curriculum composition (stacked; segment names in an HTML legend below)
  const CURR = [
    { k: 'All presentations', segs: [['Historical briefs', 128, C.base], ['New single-profile pools', 256, C.nom], ['New paired-profile reversal pools (64 × 2)', 128, C.man]] },
    { k: 'Reward-bearing', segs: [['Historical reward-bearing', 72, C.base], ['New reward-bearing', 172, C.nom], ['Not reward-bearing (512 − 244)', 268, null]] }
  ];
  CHARTS['ch-curr'] = [960, W => {
    const x0 = Math.min(160, W * 0.3), x1 = W - 14, sx = v => x0 + (x1 - x0) * v / 512, bh = 34, H = 22 + CURR.length * 56 + 34;
    let s = svgOpen(W, H, 'Composition of the 512-presentation V3.1 curriculum per arm') + hatch('hatch-curriculum');
    [0, 128, 256, 384, 512].forEach(t => (s += `<line x1="${sx(t)}" x2="${sx(t)}" y1="14" y2="${H - 34}" class="gridline"/><text x="${sx(t)}" y="${H - 18}" text-anchor="middle" class="tick">${t}</text>`));
    CURR.forEach((b, i) => {
      const y = 22 + i * 56; let acc = 0;
      s += label(x0 - 10, y + bh / 2, b.k, x0 - 12, 'font-weight="600"');
      b.segs.forEach(([k, v, c]) => {
        const xa = sx(acc), xb = sx(acc + v);
        s += `<rect x="${xa + 1}" y="${y}" width="${xb - xa - 2}" height="${bh}" fill="${c || 'url(#hatch-curriculum)'}" ${c ? '' : `stroke="${C.line}"`} data-tip="${esc(k)}: ${v} presentations"/>`;
        s += `<text x="${(xa + xb) / 2}" y="${y + bh / 2 + 5}" text-anchor="middle" class="val" style="fill:${c ? '#fbf9f4' : '#1d1b18'};stroke:${c || '#f7f4ed'}">${v}</text>`;
        acc += v;
      });
    });
    s += `<text x="${x1}" y="${H - 2}" text-anchor="end" class="note">presentations per arm (64 updates × 8 groups = 512)</text></svg>`;
    const leg = CURR.map(b => `<div class="legend" style="margin-top:4px"><b style="font-weight:600;margin-right:4px">${b.k}:</b>${b.segs.map(([k, v, c]) => `<span><i class="sq" style="${c ? 'background:' + c : 'background:repeating-linear-gradient(45deg,#f7f4ed 0 2px,#8c857a 2px 3px);outline:1px solid #d9d2c3'}"></i>${k} <span class="num">${v}</span></span>`).join('')}</div>`).join('');
    return s + leg;
  }];

  /* ---------- render at container width, re-render on resize ---------- */
  Object.entries(CHARTS).forEach(([id, [maxW, fn]]) => {
    const el = document.getElementById(id); if (!el) return;
    let last = 0;
    const draw = () => { const W = Math.round(Math.max(300, Math.min(maxW, el.clientWidth || maxW))); if (Math.abs(W - last) < 4) return; last = W; el.innerHTML = fn(W); };
    draw();
    new ResizeObserver(() => requestAnimationFrame(draw)).observe(el);
  });

  /* ---------- shared tooltip for every [data-tip] ---------- */
  const tip = document.createElement('div'); tip.className = 'tooltip'; tip.setAttribute('role', 'status'); document.body.appendChild(tip);
  document.addEventListener('pointerover', e => { const t = e.target.closest && e.target.closest('[data-tip]'); if (!t) return; tip.innerHTML = t.getAttribute('data-tip'); tip.style.opacity = 1; });
  document.addEventListener('pointermove', e => { if (tip.style.opacity !== '1') return; const x = Math.min(e.clientX + 14, window.innerWidth - tip.offsetWidth - 8); tip.style.left = x + 'px'; tip.style.top = (e.clientY + 16) + 'px'; });
  document.addEventListener('pointerout', e => { const t = e.target.closest && e.target.closest('[data-tip]'); if (t) tip.style.opacity = 0; });
})(window.Lux);
