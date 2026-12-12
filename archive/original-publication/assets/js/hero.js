/* Figure 1 — animated Cooke triplet ray trace (browser tracer, educational). */
(function (L) {
  'use strict';
  const O = L.optics;
  const cv = document.getElementById('hero-canvas');
  if (!cv) return;
  const FIELDS = [
    { deg: 0, label: '0° (on-axis)', col: '--ray-0' },
    { deg: 14, label: '14° field', col: '--ray-1' },
    { deg: -20, label: '20° field', col: '--ray-2' }
  ];
  // Fixed illustrative perturbation, exaggerated so it is visible at page scale.
  const PERT = { dr: [0.012, -0.01, 0.015, 0.008, -0.012, 0.01], dt: [0.25, -0.15, 0.2], dg: [0.35, -0.3], dec: [0.18, 0.45, -0.25], tilt: [0.006, -0.02, 0.012] };
  const PERT_SYS = O.build(PERT);
  let mode = 'nominal', playing = !L.reduceMotion, state = null, raf = 0, visible = true;

  function rayColor(v) { return O.cssVar(v); }

  function setup() {
    const [x, W, H] = O.setupCanvas(cv);
    const sys = mode === 'nominal' ? O.NOM : PERT_SYS;
    const zmin = O.Z0, zmax = O.ZF + 6, ys = 24;
    const padL = W > 640 ? 96 : 58, padR = 16, padT = 30, padB = 54;
    const s = Math.min((W - padL - padR) / (zmax - zmin), (H - padT - padB) / (2 * ys));
    const ox = padL + ((W - padL - padR) - (zmax - zmin) * s) / 2;
    const X = z => ox + (z - zmin) * s, Y = y => padT + (H - padT - padB) / 2 - y * s;
    const bundles = FIELDS.map(f => {
      const rays = O.bundle(sys, f.deg, 0.55, 11, O.ZF).map(r => {
        const p = r.pts.map(([z, y]) => [X(z), Y(y)]);
        let len = 0; for (let i = 1; i < p.length; i++) len += Math.hypot(p[i][0] - p[i - 1][0], p[i][1] - p[i - 1][1]);
        return { p, len, end: r.pts[r.pts.length - 1] };
      });
      return Object.assign({}, f, { rays });
    });
    // stop semi-aperture from the on-axis bundle at the stop surface (nominal)
    const ax = O.bundle(O.NOM, 0, 0.55, 11, O.ZF);
    const stopSemi = Math.max(...ax.map(r => Math.abs(r.pts[O.STOP + 1][1]))) + 0.15;
    state = { x, W, H, X, Y, s, sys, bundles, stopSemi };
  }

  function draw(t) {
    if (!state) return;
    const { x, W, H, X, Y, s, sys, bundles, stopSemi } = state;
    const ink = O.cssVar('--ink'), mute = O.cssVar('--mute'), gold = O.cssVar('--gold'), line = O.cssVar('--line');
    x.clearRect(0, 0, W, H);
    // optical axis
    x.strokeStyle = mute; x.lineWidth = 0.8; x.setLineDash([6, 4, 1, 4]);
    x.beginPath(); x.moveTo(X(O.Z0), Y(0)); x.lineTo(X(O.ZF + 5.5), Y(0)); x.stroke(); x.setLineDash([]);
    // nominal dashed outline when perturbed
    if (mode !== 'nominal') {
      for (let e = 0; e < 3; e++) { O.polyPath(x, O.elementPath(O.NOM.S, e, X, Y)); x.setLineDash([4, 3]); x.strokeStyle = mute; x.lineWidth = 1; x.stroke(); x.setLineDash([]); }
    }
    // glass
    for (let e = 0; e < 3; e++) {
      O.polyPath(x, O.elementPath(sys.S, e, X, Y));
      x.fillStyle = e === 1 ? 'rgba(77,106,134,0.13)' : 'rgba(77,106,134,0.07)'; x.fill();
      x.strokeStyle = ink; x.lineWidth = 1.3; x.stroke();
    }
    // aperture stop blades at the front vertex of the flint element
    const zs = O.NOM.S[O.STOP].zv - 0.25;
    x.strokeStyle = ink; x.lineWidth = 2.4;
    x.beginPath(); x.moveTo(X(zs), Y(stopSemi)); x.lineTo(X(zs), Y(stopSemi + 4)); x.moveTo(X(zs), Y(-stopSemi)); x.lineTo(X(zs), Y(-stopSemi - 4)); x.stroke();
    // sensor plane
    x.strokeStyle = gold; x.lineWidth = 2.5;
    x.beginPath(); x.moveTo(X(O.ZF), Y(22)); x.lineTo(X(O.ZF), Y(-22)); x.stroke();
    // rays (static)
    for (const b of bundles) {
      const col = rayColor(b.col);
      for (const r of b.rays) {
        x.beginPath(); r.p.forEach(([a, c], i) => (i ? x.lineTo(a, c) : x.moveTo(a, c)));
        x.strokeStyle = col; x.globalAlpha = 0.38; x.lineWidth = 0.9; x.stroke(); x.globalAlpha = 1;
      }
    }
    // travelling light pulses along the traced paths
    if (playing) {
      for (const b of bundles) {
        const col = rayColor(b.col);
        for (const r of b.rays) {
          const seg = 26, period = r.len + seg * 4;
          x.beginPath(); r.p.forEach(([a, c], i) => (i ? x.lineTo(a, c) : x.moveTo(a, c)));
          x.setLineDash([seg, period]); x.lineDashOffset = -((t / 7) % period) + seg;
          x.strokeStyle = col; x.lineWidth = 2.2; x.stroke(); x.setLineDash([]);
        }
      }
    }
    // image points
    for (const b of bundles) {
      const ys = b.rays.map(r => r.end[1]); if (!ys.length) continue;
      const ymid = ys.reduce((a, c) => a + c, 0) / ys.length;
      x.fillStyle = rayColor(b.col); x.beginPath(); x.arc(X(O.ZF), Y(ymid), 3.2, 0, 7); x.fill();
    }
    // labels
    const f = '500 12.5px "Source Sans 3", sans-serif', fs = '500 11.5px "JetBrains Mono", monospace';
    const big = W > 640;
    O.label(x, big ? 'L1 · SK16' : 'L1', X(1.6), Y(11.6), ink, 'center', f);
    O.label(x, big ? 'L2 · F2' : 'L2', X(O.NOM.S[2].zv + 0.6), Y(7.6), ink, 'center', f);
    O.label(x, big ? 'L3 · SK16' : 'L3', X(O.NOM.S[4].zv + 1.6), Y(10.6), ink, 'center', f);
    O.label(x, big ? 'aperture stop' : 'stop', X(zs), Y(-stopSemi - 4) + 15, ink, 'center', f);
    O.label(x, 'sensor plane', X(O.ZF), Y(22) - 8, gold, 'center', f);
    if (big) O.label(x, 'optical axis', X(O.ZF + 5.4), Y(0) - 6, mute, 'right', f);
    // field-angle labels, right-aligned just left of where each bundle enters
    for (const b of bundles) {
      const mid = b.rays[Math.floor(b.rays.length / 2)]; if (!mid) continue;
      const [px, py] = mid.p[0];
      O.label(x, big ? b.label : b.label.replace(' (on-axis)', '').replace(' field', ''), px - 6, py + 4, rayColor(b.col), 'right', f);
    }
    // focal length dimension: rear principal plane to paraxial focus
    const P = mode === 'nominal' ? O.PAR : O.paraxial(sys);
    const yd = -23.5;
    x.strokeStyle = ink; x.lineWidth = 1;
    x.beginPath(); x.moveTo(X(P.zP), Y(yd)); x.lineTo(X(P.zF), Y(yd));
    x.moveTo(X(P.zP), Y(yd) - 5); x.lineTo(X(P.zP), Y(yd) + 5); x.moveTo(X(P.zF), Y(yd) - 5); x.lineTo(X(P.zF), Y(yd) + 5); x.stroke();
    x.setLineDash([2, 3]); x.strokeStyle = mute; x.beginPath(); x.moveTo(X(P.zP), Y(yd)); x.lineTo(X(P.zP), Y(0)); x.stroke(); x.setLineDash([]);
    O.label(x, big ? `focal length f′ ≈ ${P.efl.toFixed(1)} mm   (rear principal plane → paraxial focus)` : `f′ ≈ ${P.efl.toFixed(1)} mm`, (X(P.zP) + X(P.zF)) / 2, Y(yd) + 18, ink, 'center', big ? fs : '500 10px "JetBrains Mono", monospace');
    if (mode !== 'nominal') O.label(x, big ? 'perturbed (errors exaggerated, illustrative) · dashed = nominal' : 'perturbed, exaggerated · dashed = nominal', W - 10, 16, O.cssVar('--neg'), 'right', f);
  }

  function frame(t) { draw(t); if (playing && visible) raf = requestAnimationFrame(frame); }
  function restart() { cancelAnimationFrame(raf); if (playing && visible) raf = requestAnimationFrame(frame); else draw(0); }

  new ResizeObserver(() => requestAnimationFrame(() => { setup(); draw(performance.now()); })).observe(cv);
  new IntersectionObserver(es => { visible = es[0].isIntersecting; restart(); }).observe(cv);

  const seg = document.getElementById('hero-mode');
  seg.addEventListener('click', e => {
    const b = e.target.closest('button[data-mode]'); if (!b) return;
    mode = b.dataset.mode;
    [...seg.children].forEach(c => c.setAttribute('aria-pressed', c === b));
    setup(); restart();
  });
  const play = document.getElementById('hero-play');
  const syncPlay = () => { play.textContent = playing ? 'Pause light' : 'Animate light'; play.setAttribute('aria-pressed', playing); };
  play.addEventListener('click', () => { playing = !playing; syncPlay(); restart(); });
  syncPlay();
  const efl = document.getElementById('hero-efl'); if (efl) efl.textContent = O.PAR.efl.toFixed(1);
  window.addEventListener('beforeprint', () => { playing = false; syncPlay(); setup(); draw(0); });
})(window.Lux);
