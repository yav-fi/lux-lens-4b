/* Lux.optics — a simplified, independent 2D meridional Snell's-law tracer for the
   Cooke triplet (SK16 / F2 / SK16). EDUCATIONAL ONLY: this is not Optiland and
   does not reproduce the research environment's refinement, MTF or feasibility checks. */
window.Lux = window.Lux || {};
(function (L) {
  'use strict';
  // Two-term Cauchy approximations, wavelength in µm.
  const GLASS = { SK16: [1.6048, 0.005387], F2: [1.59417, 0.008927] };
  const nAt = (g, lam) => (g ? GLASS[g][0] + GLASS[g][1] / (lam * lam) : 1);

  // Cooke triplet prescription (Optiland reference lens): radius, thickness to next surface, glass after, clear semi-aperture.
  const BASE = [
    { R: 22.01359, t: 3.25896, g: 'SK16', a: 9.6 },
    { R: -435.76044, t: 6.00755, g: null, a: 9.6 },
    { R: -22.21328, t: 0.99997, g: 'F2', a: 5.4 },
    { R: 20.29192, t: 4.75041, g: null, a: 5.4 },
    { R: 79.6836, t: 2.95208, g: 'SK16', a: 8.6 },
    { R: -18.39533, t: 42.20778, g: null, a: 8.6 }
  ];
  const zeroErr = () => ({ dr: [0, 0, 0, 0, 0, 0], dt: [0, 0, 0], dg: [0, 0], dec: [0, 0, 0], tilt: [0, 0, 0] });

  /* err: dr = fractional radius error per surface; dt = centre-thickness error per element (mm);
     dg = air-gap error between elements (mm); dec = element decenter (mm); tilt = element tilt (rad).
     Both faces of an element move together about the front vertex. */
  function build(err) {
    err = err || zeroErr();
    const S = [];
    let z = 0;
    for (let e = 0; e < 3; e++) {
      const f = BASE[2 * e], b = BASE[2 * e + 1];
      const dec = err.dec[e], th = err.tilt[e];
      const R1 = f.R * (1 + err.dr[2 * e]), R2 = b.R * (1 + err.dr[2 * e + 1]);
      const tc = f.t + err.dt[e];
      S.push({ zv: z, yv: dec, th, c: 1 / R1, a: f.a, g: f.g, el: e, face: 0 });
      S.push({ zv: z + tc * Math.cos(th), yv: dec + tc * Math.sin(th), th, c: 1 / R2, a: b.a, g: b.g, el: e, face: 1 });
      z += tc + b.t + (e < 2 ? err.dg[e] : 0);
    }
    return { S, img: z };
  }

  function trace(sys, ray, lam, zEnd) {
    let { y, z, dy, dz } = ray, n1 = 1;
    const pts = [[z, y]];
    for (const s of sys.S) {
      const co = Math.cos(s.th), si = Math.sin(s.th);
      let ly = (y - s.yv) * co - (z - s.zv) * si, lz = (y - s.yv) * si + (z - s.zv) * co;
      let ldy = dy * co - dz * si, ldz = dy * si + dz * co;
      const c = s.c, b = 2 * c * (ly * ldy + lz * ldz) - 2 * ldz, k = c * (ly * ly + lz * lz) - 2 * lz, disc = b * b - 4 * c * k;
      if (disc < 0) return null;
      const t = 2 * k / (-b + Math.sqrt(disc));
      ly += t * ldy; lz += t * ldz;
      if (Math.abs(ly) > s.a) return null; // vignetted
      let ny = c * ly, nz = c * lz - 1;
      const nl = Math.hypot(ny, nz); ny /= nl; nz /= nl;
      let ci = ny * ldy + nz * ldz;
      if (ci < 0) { ny = -ny; nz = -nz; ci = -ci; }
      const n2 = nAt(s.g, lam), mu = n1 / n2, ct2 = 1 - mu * mu * (1 - ci * ci);
      if (ct2 < 0) return null;
      const g = Math.sqrt(ct2) - mu * ci;
      ldy = mu * ldy + g * ny; ldz = mu * ldz + g * nz; n1 = n2;
      y = s.yv + ly * co + lz * si; z = s.zv - ly * si + lz * co;
      dy = ldy * co + ldz * si; dz = -ldy * si + ldz * co;
      pts.push([z, y]);
    }
    const t = (zEnd - z) / dz;
    y += t * dy; z = zEnd; pts.push([z, y]);
    return { pts, y, dy, dz };
  }

  const STOP = 2, EPD = 10, Z0 = -14;
  // A bundle of n parallel rays at field angle deg, aimed so the chief ray crosses the stop centre.
  function bundle(sys, deg, lam, n, zEnd, epd) {
    epd = epd || EPD;
    const u = deg * Math.PI / 180, dy = Math.sin(u), dz = Math.cos(u);
    const sub = { S: sys.S.slice(0, STOP + 1) };
    const at = h => { const p = trace(sub, { y: h, z: Z0, dy, dz }, lam, sys.S[STOP].zv); return p ? p.pts[STOP + 1][1] - sys.S[STOP].yv : NaN; };
    let h0 = (Z0 - 4) * Math.tan(u), h1 = h0 + 1;
    for (let i = 0; i < 14; i++) {
      const f0 = at(h0), f1 = at(h1);
      if (!isFinite(f0) || !isFinite(f1) || f1 === f0) break;
      const h2 = h1 - f1 * (h1 - h0) / (f1 - f0); h0 = h1; h1 = h2;
      if (Math.abs(f1) < 1e-8) break;
    }
    const out = [];
    for (let i = 0; i < n; i++) {
      const p = -epd / 2 + epd * i / (n - 1);
      const r = trace(sys, { y: h1 + p / dz, z: Z0, dy, dz }, lam, zEnd);
      if (r) { r.p = p / (epd / 2); out.push(r); }
    }
    return out;
  }
  const spotAt = (rays, z) => rays.map(r => { const [zl, yl] = r.pts[r.pts.length - 1]; return { y: yl + (z - zl) * r.dy / r.dz, p: r.p }; });
  const rms = s => { if (s.length < 3) return Infinity; const m = s.reduce((a, r) => a + r.y, 0) / s.length; return Math.sqrt(s.reduce((a, r) => a + (r.y - m) ** 2, 0) / s.length); };
  function bestFocus(sys, lo, hi, step) {
    const r = bundle(sys, 0, 0.55, 21, sys.img);
    let best = sys.img, bv = Infinity;
    for (let z = lo; z <= hi; z += step || 0.005) { const v = rms(spotAt(r, z)); if (v < bv) { bv = v; best = z; } }
    return best;
  }
  // Paraxial focal length from the browser tracer: rear principal plane and focal point.
  function paraxial(sys) {
    const h = 0.05, r = trace(sys, { y: h, z: Z0, dy: 0, dz: 1 }, 0.55, sys.img);
    const [zl, yl] = r.pts[r.pts.length - 1], m = r.dy / r.dz;
    const zF = zl - yl / m, zP = zl + (h - yl) / m;
    return { zF, zP, efl: zF - zP };
  }

  const NOM = build(null);
  const ZF = bestFocus(NOM, NOM.img - 1, NOM.img + 1);
  const PAR = paraxial(NOM);

  function rng(seed) { let s = seed % 2147483647; if (s <= 0) s += 2147483646; return () => (s = s * 16807 % 2147483647) / 2147483647; }

  // Outline of one element as a closed polygon in screen coordinates.
  function elementPath(S, e, X, Y, steps) {
    steps = steps || 32;
    const out = [];
    for (const [s, dir] of [[S[2 * e], 1], [S[2 * e + 1], -1]]) {
      const co = Math.cos(s.th), si = Math.sin(s.th), a = s.a;
      for (let i = 0; i <= steps; i++) {
        const ly = dir * (-a + 2 * a * i / steps), q = s.c * s.c * ly * ly;
        const lz = s.c * ly * ly / (1 + Math.sqrt(Math.max(0, 1 - q)));
        out.push([X(s.zv - ly * si + lz * co), Y(s.yv + ly * co + lz * si)]);
      }
    }
    return out;
  }
  function polyPath(ctx, p) { ctx.beginPath(); p.forEach(([a, b], i) => (i ? ctx.lineTo(a, b) : ctx.moveTo(a, b))); ctx.closePath(); }
  function svgPath(p) { return 'M' + p.map(q => q[0].toFixed(1) + ' ' + q[1].toFixed(1)).join('L') + 'Z'; }

  function setupCanvas(cv) {
    const r = cv.getBoundingClientRect(), d = window.devicePixelRatio || 1;
    cv.width = Math.max(1, Math.round(r.width * d)); cv.height = Math.max(1, Math.round(r.height * d));
    const x = cv.getContext('2d'); x.setTransform(d, 0, 0, d, 0, 0);
    return [x, r.width, r.height];
  }
  function cssVar(n) { return getComputedStyle(document.documentElement).getPropertyValue(n).trim(); }
  function label(x, t, px, py, col, align, font) {
    x.font = font || '500 12.5px "Source Sans 3", sans-serif';
    x.textAlign = align || 'center'; x.lineJoin = 'round';
    x.lineWidth = 4; x.strokeStyle = cssVar('--paper') || '#f7f4ed'; x.strokeText(t, px, py);
    x.fillStyle = col || cssVar('--ink'); x.fillText(t, px, py);
  }

  // Small static SVG of a lens system (used by pipeline illustrations).
  function lensSVG(sys, o) {
    o = Object.assign({ w: 140, h: 80, col: '#1d1b18', fill: 0.08, sensor: null, rays: false, dashed: null }, o || {});
    const zmax = ZF + 3, s = Math.min((o.w - 8) / (zmax + 3), (o.h - 6) / 22), X = z => 4 + (z + 3) * s, Y = y => o.h / 2 - y * s;
    let out = '';
    if (o.dashed) for (let e = 0; e < 3; e++) out += `<path d="${svgPath(elementPath(o.dashed.S, e, X, Y, 16))}" fill="none" stroke="${o.col}" stroke-opacity=".55" stroke-dasharray="3 3" stroke-width="1"/>`;
    for (let e = 0; e < 3; e++) out += `<path d="${svgPath(elementPath(sys.S, e, X, Y, 16))}" fill="${o.col}" fill-opacity="${o.fill}" stroke="${o.col}" stroke-width="1"/>`;
    if (o.rays) for (const r of bundle(sys, 0, 0.55, 5, o.sensor != null ? o.sensor : ZF)) out += `<polyline points="${r.pts.map(([z, y]) => X(z).toFixed(1) + ',' + Y(y).toFixed(1)).join(' ')}" fill="none" stroke="${o.col}" stroke-opacity=".35" stroke-width=".8"/>`;
    if (o.sensor != null) out += `<line x1="${X(o.sensor)}" x2="${X(o.sensor)}" y1="${Y(10)}" y2="${Y(-10)}" stroke="#9a7428" stroke-width="1.5"/>`;
    return `<svg viewBox="0 0 ${o.w} ${o.h}" role="img" aria-hidden="true">${out}</svg>`;
  }

  L.optics = { GLASS, BASE, zeroErr, build, trace, bundle, spotAt, rms, bestFocus, paraxial, NOM, ZF, PAR, STOP, EPD, Z0, rng, elementPath, polyPath, svgPath, setupCanvas, cssVar, label, lensSVG };
  L.reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
})(window.Lux);
