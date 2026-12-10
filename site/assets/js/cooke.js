/* Figure 12 — historical Cooke robustness contrast (train-cohort000-contrast-spec006-standard-adjusted).
   Counts are from the report. Pairing counts are derived: 80 discordant builds, all favouring starter 4,
   so 28 builds pass for both, 80 pass only for starter 4, 20 fail for both. Cell positions are schematic. */
(function (L) {
  'use strict';
  const root = document.getElementById('cooke');
  if (!root) return;
  const N = 128, BOTH = 28, ONLY4 = 80, NONE = 20; // BOTH + ONLY4 = 108 (starter 4); BOTH = 28 (starter 6)
  const cls4 = [], cls6 = [];
  for (let i = 0; i < N; i++) {
    if (i < BOTH) { cls4.push('p both'); cls6.push('p both'); }
    else if (i < BOTH + ONLY4) { cls4.push('p'); cls6.push('f'); }
    else { cls4.push('f'); cls6.push('f'); }
  }
  const lab = c => (c.startsWith('p') ? 'pass' : 'fail');
  const grid = (cls, who) => cls.map((c, i) => `<i class="${c}" title="Paired draw ${i + 1}: starter ${who} ${lab(c)}"></i>`).join('');
  root.querySelector('#cooke-g4').innerHTML = grid(cls4, 4);
  root.querySelector('#cooke-g6').innerHTML = grid(cls6, 6);

  // Two small paired charts: initial MTF (higher = sharper) vs fresh pass rate (with Wilson 95% CI).
  function bars(svgId, title, rows, max, fmt, ci, axisLabel, ticks) {
    const W = 420, H = 120, x0 = 96, x1 = W - 70, bh = 22;
    const sx = v => x0 + (x1 - x0) * v / max;
    let s = `<svg viewBox="0 0 ${W} ${H}" width="${W}" class="chart" role="img" aria-label="${title}">`;
    ticks.forEach(t => { s += `<line x1="${sx(t)}" x2="${sx(t)}" y1="6" y2="${H - 26}" class="gridline"/><text x="${sx(t)}" y="${H - 12}" text-anchor="middle" class="tick">${fmt(t, true)}</text>`; });
    rows.forEach((r, i) => {
      const y = 12 + i * (bh + 14);
      s += `<text x="${x0 - 8}" y="${y + bh / 2 + 4}" text-anchor="end" class="lab">${r.k}</text>`;
      s += `<rect x="${x0}" y="${y}" width="${sx(r.v) - x0}" height="${bh}" fill="${r.c}" data-tip="${r.k}: ${fmt(r.v)}${r.ci ? ' (Wilson 95% CI ' + r.ci[0] + '–' + r.ci[1] + '%)' : ''}"/>`;
      if (r.ci) s += `<line x1="${sx(r.ci[0] / 100)}" x2="${sx(r.ci[1] / 100)}" y1="${y + bh / 2}" y2="${y + bh / 2}" stroke="#1d1b18" stroke-width="1.4"/><line x1="${sx(r.ci[0] / 100)}" x2="${sx(r.ci[0] / 100)}" y1="${y + 6}" y2="${y + bh - 6}" stroke="#1d1b18"/><line x1="${sx(r.ci[1] / 100)}" x2="${sx(r.ci[1] / 100)}" y1="${y + 6}" y2="${y + bh - 6}" stroke="#1d1b18"/>`;
      s += `<text x="${Math.max(sx(r.v), r.ci ? sx(r.ci[1] / 100) : 0) + 6}" y="${y + bh / 2 + 4}" class="val">${fmt(r.v)}</text>`;
    });
    s += `<line x1="${x0}" x2="${x0}" y1="6" y2="${H - 26}" class="axis"/><text x="${x1}" y="${H - 1}" text-anchor="end" class="note">${axisLabel}</text></svg>`;
    root.querySelector(svgId).innerHTML = s;
  }
  bars('#cooke-mtf', 'Initial mean target MTF: starter 4 0.529, starter 6 0.574', [{ k: 'Starter 4', v: 0.529, c: '#8c857a' }, { k: 'Starter 6', v: 0.574, c: '#4d6a86' }], 1, (v, t) => (t ? String(v) : v.toFixed(3)), null, 'initial mean target MTF (unitless, 0–1)', [0, 0.25, 0.5, 0.75, 1]);
  bars('#cooke-yield', 'Fresh simulated build pass rate: starter 4 84.4%, starter 6 21.9%', [{ k: 'Starter 4', v: 108 / 128, c: '#8c857a', ci: [77.1, 89.7] }, { k: 'Starter 6', v: 28 / 128, c: '#4d6a86', ci: [15.6, 29.8] }], 1, (v, t) => (t ? (v * 100).toFixed(0) + '%' : (v * 100).toFixed(1) + '%'), null, 'fresh simulated builds passing (%, of 128)', [0, 0.25, 0.5, 0.75, 1]);
})(window.Lux);
