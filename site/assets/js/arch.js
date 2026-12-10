/* Figure 13 — V3.1 system architecture as a responsive SVG (horizontal on wide screens, vertical on narrow).
   Independent confirmation feeds evaluation only; it never reaches training or checkpoint selection. */
(function (L) {
  'use strict';
  const host = document.getElementById('arch');
  if (!host) return;
  const esc = s => s.replace(/&/g, '&amp;').replace(/</g, '&lt;');

  function box(x, y, w, h, lines, cls) {
    let s = `<rect x="${x}" y="${y}" width="${w}" height="${h}" class="box ${cls || ''}" rx="1"/>`;
    const lh = 16, top = y + h / 2 - (lines.length * lh) / 2 + 12;
    lines.forEach((t, i) => {
      s += `<text x="${x + 12}" y="${top + i * lh}" ${i === 0 ? 'font-weight="600"' : 'fill="#4a463f"'} font-size="${i === 0 ? 13.5 : 12.5}">${esc(t)}</text>`;
    });
    return s;
  }
  const arrow = (d, cls) => `<path d="${d}" class="flow ${cls || ''}" marker-end="url(#ar-${cls || 'flow'})"/>`;
  const header = (x, n, t) => `<text x="${x}" y="22" class="st-num">STAGE ${n}</text><text x="${x}" y="46" class="st-title">${t}</text>`;
  const defs = `<defs>${[['flow', '#4a463f'], ['eval', '#3f6787'], ['sel', '#9a7428']].map(([k, c]) => `<marker id="ar-${k}" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L8 4L0 8Z" fill="${c}"/></marker>`).join('')}</defs>`;

  function horizontal() {
    const W = 1160, H = 704, w = 250, X = [12, 307, 602, 897];
    let s = defs;
    X.forEach((x, i) => (s += `<rect x="${x - 6}" y="62" width="${w + 12}" height="562" class="lane"/>` + header(x, i + 1, ['Optical task production', 'Matched training', 'Checkpoint selection', 'Independent evaluation'][i])));
    // Stage 1
    const S1 = [
      ['Mac and GCP CPU workers', 'cross-platform parity checked'],
      ['Candidate generation', 'audited parents → 8 starters / brief'],
      ['Optiland refinement', 'bounded 25-trial optimizer'],
      ['Nominal checks', 'EFL, f/#, track, throughput, MTF'],
      ['Paired manufacturing simulations', 'common draws, purpose-keyed streams'],
      ['Training reward certification', 'verified tiers · BH q = 0.05 · freeze']
    ];
    S1.forEach((l, i) => { const y = 78 + i * 74; s += box(X[0], y, w, 56, l, i === 5 ? 'key' : ''); if (i < 5) s += arrow(`M137 ${y + 56}V${y + 72}`); });
    s += `<text x="${X[0] + 6}" y="694" font-size="11.5" fill="#6f695f">frozen data products, generated once before training</text>`;
    // Stage 2
    s += `<rect x="${X[1]}" y="78" width="${w}" height="400" class="box alt"/>`;
    ['Identical base model and settings', 'Qwen3.5-4B · seed 17 · rank-16 LoRA', 'Adam 2e-5 · 64 updates × 8 groups', '64 digit draws / group · syntax loss'].forEach((t, i) => (s += `<text x="${X[1] + 12}" y="${102 + i * 17}" font-size="${i ? 12.5 : 13.5}" ${i ? 'fill="#4a463f"' : 'font-weight="600"'}>${t}</text>`));
    s += box(X[1] + 22, 250, w - 32, 90, ['Nominal-only GRPO arm', 'nominal reward only'], '');
    s += box(X[1] + 22, 370, w - 32, 90, ['Manufacturing-aware GRPO arm', '+ certified yield-tier bonus'], '');
    s += box(X[1], 530, w, 80, ['Frozen 512-presentation curriculum', 'per arm · 244 reward-bearing groups', 'cached rewards; no ray tracing in updates'], 'key');
    s += arrow(`M${X[1] + 12} 530V295H${X[1] + 20}`) + arrow(`M${X[1] + 12} 415H${X[1] + 20}`);
    // Stage 3
    s += box(X[2], 78, w, 46, ['Freeze update-32 sampler IDs'], 'key');
    s += box(X[2], 146, w, 92, ['Registered selection rule', '≥96% validity in both arms', '≥96.4249% clearance-conditional yield', 'earliest dose within 1 pt of best'], '');
    s += box(X[2], 262, w, 216, ['Matched checkpoints', 'updates 32 · 48 · 64, both arms', 'calibration yield and', 'clearance-conditional yield'], '');
    s += box(X[2], 530, w, 80, ['Separate calibration panel', '24 briefs · 8 synthetic parents', '+ historical clearance challenge (24)'], '');
    s += arrow(`M${X[1] + w - 10} 295H${X[2] - 2}`) + arrow(`M${X[1] + w - 10} 415H${X[2] - 2}`);
    s += arrow(`M727 530V480`) + arrow(`M727 262V240`) + arrow(`M727 146V126`);
    // Stage 4
    s += box(X[3], 78, w, 72, ['Three hosted samplers', 'untouched Qwen + two selected IDs'], '');
    s += box(X[3], 192, w, 88, ['Unrestricted simulated yield', '2 orders × 24 completions / brief', '+ forced-prefix diagnostic'], '');
    s += box(X[3], 318, w, 84, ['Paired lineage statistics', 'sign-flip test (199,999 draws)', 'stratified bootstrap CI (10,000)'], '');
    s += box(X[3], 432, w, 66, ['Archive adapters and receipts', 'after independent evaluation'], '');
    s += box(X[3], 628, w, 56, ['Export portable adapters', 'completed before confirmation'], '');
    s += arrow(`M852 113H864V656H895`, 'sel');
    s += arrow(`M1147 656H1154V465H1149`);
    s += box(X[3], 530, w, 80, ['Independent confirmation panel', '96 briefs · 24 synthetic lineages', '128 fresh builds per feasible ID'], 'key');
    s += arrow(`M${X[2] + w} 101H${X[3] - 2}`, 'sel');
    s += arrow(`M1022 150V190`) + arrow(`M1022 280V316`) + arrow(`M1022 402V430`);
    s += arrow(`M${X[3]} 570H${X[3] - 20}V236H${X[3] - 2}`, 'eval');
    s += arrow(`M162 504V640H432V612`);
    s += `<text x="180" y="635" font-size="11.5" fill="#4a463f">training roster</text>`;
    return { W, H, s };
  }

  function vertical() {
    const W = 420, x = 16, w = 340, cx = x + w / 2;
    let s = defs, y = 0, hs = '';
    const halo = 'paint-order="stroke" stroke="#f7f4ed" stroke-width="6" stroke-linejoin="round"';
    const head = (n, t) => { hs += `<text x="${x}" y="${y + 20}" class="st-num" ${halo}>STAGE ${n}</text><text x="${x}" y="${y + 42}" class="st-title" ${halo}>${t}</text>`; y += 54; };
    const down = (x0, h, cls) => { s += arrow(`M${x0} ${y}V${y + h - 2}`, cls); y += h; };
    head(1, 'Optical task production');
    const S1 = [['Mac and GCP CPU workers'], ['Candidate generation', '8 starters per brief'], ['Optiland refinement', 'bounded 25-trial optimizer'], ['Nominal checks'], ['Paired manufacturing simulations'], ['Reward certification', 'verified tiers · hash and freeze']];
    S1.forEach((l, i) => { const h = l.length > 1 ? 50 : 36; s += box(x, y, w, h, l, i === 5 ? 'key' : ''); y += h; if (i < 5) down(cx, 16); });
    s += `<text x="${cx}" y="${y + 18}" font-size="11.5" fill="#4a463f" text-anchor="middle">training roster ↓</text>`;
    const yR = y; y += 30;
    head(2, 'Matched training');
    s += arrow(`M${cx} ${yR}V${y - 2}`);
    s += box(x, y, w, 64, ['Frozen 512-presentation curriculum', '244 reward-bearing groups per arm', 'cached rewards; no ray tracing in updates'], 'key'); y += 64;
    y += 16;
    s += `<rect x="${x}" y="${y}" width="${w}" height="132" class="box alt"/><text x="${x + 12}" y="${y + 20}" font-weight="600" font-size="13">Identical base model and settings</text><text x="${x + 12}" y="${y + 37}" font-size="12" fill="#4a463f">Qwen3.5-4B · seed 17 · rank-16 LoRA · 64 updates</text>`;
    s += arrow(`M${x + 87} ${y - 16}V${y + 62}`) + arrow(`M${x + 252} ${y - 16}V${y + 62}`);
    s += box(x + 10, y + 64, 155, 58, ['Nominal-only', 'GRPO arm'], '') + box(x + 175, y + 64, 155, 58, ['Manufacturing-aware', 'GRPO arm + tier bonus'], '');
    const armBottom = y + 122; y += 132;
    head(3, 'Checkpoint selection');
    const evW = 214;
    s += arrow(`M${x + 87} ${armBottom}V${y - 2}`) + arrow(`M${x + 252} ${armBottom}V${y - 24}H${x + 180}V${y - 2}`);
    s += box(x, y, evW, 66, ['Matched checkpoints', 'updates 32 · 48 · 64'], '');
    s += box(x + evW + 12, y, w - evW - 12, 66, ['Calibration', '24 briefs +', 'clearance 24'], '');
    s += arrow(`M${x + evW + 12} ${y + 33}H${x + evW + 2}`);
    y += 66; down(x + evW / 2, 18);
    s += box(x, y, w, 64, ['Registered selection rule', '≥96% validity · ≥96.4249% clearance', 'earliest dose within 1 pt of best'], ''); y += 64;
    down(cx, 18);
    s += box(x, y, w, 36, ['Freeze update-32 sampler IDs'], 'key'); y += 36;
    const ySel = y - 18;
    down(cx, 18, 'sel');
    s += box(x, y, w, 50, ['Export both portable adapters', 'preserve exact factors and hashes'], ''); y += 50;
    const yExport = y - 25; y += 10;
    head(4, 'Independent evaluation'); y += 12;
    s += arrow(`M${x} ${ySel}H8V${y + 32}H${x - 2}`, 'sel');
    s += box(x, y, 160, 64, ['Three hosted', 'samplers: Qwen +', 'two selected IDs'], '') + box(x + 172, y, 168, 64, ['Independent', 'confirmation: 96', 'briefs · 24 lineages'], 'key');
    y += 64;
    s += arrow(`M${x + 80} ${y}V${y + 18}`) + arrow(`M${x + 256} ${y}V${y + 18}`, 'eval'); y += 20;
    s += box(x, y, w, 50, ['Unrestricted yield', '+ forced-prefix diagnostic'], ''); y += 50;
    down(cx, 18);
    s += box(x, y, w, 50, ['Paired lineage sign-flip tests', 'stratified bootstrap CI'], ''); y += 50;
    down(cx, 18);
    s += arrow(`M${x + w} ${yExport}H374V${y + 25}H${x + w + 2}`);
    s += box(x, y, w, 50, ['Reproducibility archive', 'adapters, labels and receipts'], ''); y += 58;
    return { W, H: y, s: s + hs };
  }

  let last = '';
  function render() {
    const narrow = host.clientWidth < 720, key = narrow ? 'v' : 'h';
    if (key === last) return; last = key;
    const { W, H, s } = narrow ? vertical() : horizontal();
    host.innerHTML = `<svg class="arch" viewBox="0 0 ${W} ${H}" role="img" aria-labelledby="arch-t arch-d"><title id="arch-t">V3.1 system architecture</title><desc id="arch-d">Four stages: optical task production on Mac and GCP CPU workers; matched nominal-only and manufacturing-aware GRPO training on a frozen 512-presentation curriculum; checkpoint selection at updates 32, 48 and 64 on a separate calibration panel and historical clearance challenge, freezing the update-32 sampler IDs and exporting both portable adapters before independent evaluation of untouched Qwen and both selected hosted samplers on 96 briefs across 24 synthetic lineages. The independent confirmation panel feeds evaluation only.</desc>${s}</svg>`;
  }
  new ResizeObserver(() => requestAnimationFrame(render)).observe(host);
})(window.Lux);
