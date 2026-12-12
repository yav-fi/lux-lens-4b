/* Figure 2 — the complete optical decision pipeline (one episode). */
(function (L) {
  'use strict';
  const O = L.optics;
  const root = document.getElementById('pipeline');
  if (!root) return;
  const INK = '#1d1b18', GOLD = '#9a7428', MUTE = '#6f695f';

  // Eight illustrative starter shapes derived from the Cooke triplet (not real candidate prescriptions).
  const R = O.rng(311);
  const VARS = Array.from({ length: 8 }, () => {
    const e = O.zeroErr();
    e.dr = e.dr.map(() => (R() - 0.5) * 0.5); e.dt = e.dt.map(() => (R() - 0.5) * 1.6); e.dg = e.dg.map(() => (R() - 0.5) * 2);
    return O.build(e);
  });
  const PICK = 4; // local ID shown in the illustration

  const STAGES = [
    {
      n: 'Camera brief', who: 'input', text: `
        <h4>A specification and a tolerance profile</h4>
        <p>Each task begins with a common camera brief: effective focal length (EFL) with tolerance, f-number, maximum track length, minimum pupil throughput and a table of MTF thresholds by field angle, slice and spatial frequency. A provisional manufacturing tolerance profile is attached.</p>
        <p>Historical profiles are <code>precision-fixed</code>, <code>standard-fixed</code>, <code>standard-adjusted</code> and <code>economy-adjusted</code>; V3.1 adds provisional targeted profiles. Tolerance distributions are provisional and have not been externally reviewed.</p>`,
      fig: () => `
        <p class="chart-title">Brief fields presented to the model</p>
        <dl class="kv">
          <dt>Focal length</dt><dd>EFL target ± tolerance (mm)</dd>
          <dt>Aperture</dt><dd>f-number target ± tolerance</dd>
          <dt>Packaging</dt><dd>maximum track length (mm)</dd>
          <dt>Throughput</dt><dd>minimum pupil throughput</dd>
          <dt>Imaging</dt><dd>MTF minimum per field · slice · lp/mm</dd>
          <dt>Yield target</dt><dd>simulated build pass fraction</dd>
        </dl>
        <p class="chart-title">Example profile: standard-adjusted <span class="tag meas">from report</span></p>
        <dl class="kv">
          <dt>Radius</dt><dd>σ 0.0007 (fractional)</dd>
          <dt>Centre thickness</dt><dd>± 0.010 mm</dd>
          <dt>Air gap</dt><dd>± 0.008 mm</dd>
          <dt>Decenter</dt><dd>σ 0.007 mm</dd>
          <dt>Tilt</dt><dd>± 0.028°</dd>
          <dt>Sensor refocus</dt><dd>± 0.12 mm in 0.015 mm steps</dd>
        </dl>`
    },
    {
      n: 'Eight candidates', who: 'environment', text: `
        <h4>Eight independent starters, measured in advance</h4>
        <p>The environment builds a pool of eight candidate air-spaced spherical doublets or triplets. Candidate IDs and display positions are randomized deterministically. Each starter is traced at 128 pupil samples (256 near thresholds), and finite-difference sensitivity probes are computed: a 50 µm sensor shift, a 0.1% front-radius change and a 10 µm front-element decenter.</p>
        <p>The model sees only initial optical features: focal length, f-number, track, MTF, throughput, clearances, glass sequence, radii, spacings, probes and the numerical tolerance profile. It never sees refined outcomes or simulated-yield labels.</p>`,
      fig: () => `
        <div style="display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px 10px">${VARS.map((v, i) => `<div style="text-align:center;font:12.5px var(--mono);color:${i + 1 === PICK ? INK : MUTE}">${O.lensSVG(v, { col: i + 1 === PICK ? GOLD : INK, fill: i + 1 === PICK ? 0.18 : 0.06 })}ID ${i + 1}</div>`).join('')}</div>
        <p class="small" style="margin:10px 0 0"><span class="tag ill">illustrative</span>Shapes are perturbations of the Cooke triplet drawn by the browser tracer, not actual candidate prescriptions.</p>`
    },
    {
      n: 'Model selection', who: 'Qwen3.5-4B', model: true, text: `
        <h4>The model’s only action: one integer</h4>
        <p>Qwen3.5-4B (non-thinking renderer, rank-16 LoRA) reads the brief, profile and eight candidates and returns one starter ID as strict JSON under contract <code>lux-selection-v2.0</code>. It does not generate, edit or optimize the prescription.</p>
        <p>During V3.1 training the spaced JSON prefix is forced, so the policy is the distribution over the eight legal digit tokens (normalized at T = 2). In unrestricted evaluation the model must emit the full JSON itself; invalid JSON earns zero.</p>`,
      fig: () => `
        <p class="chart-title">Model output</p>
        <div class="json">{"starter_id": <span class="d">${PICK}</span>}</div>
        <p class="small" style="margin:10px 0 2px">The eight legal digit tokens after the common prefix <code>{"starter_id": </code></p>
        <div class="digits">${[1, 2, 3, 4, 5, 6, 7, 8].map(d => `<span class="${d === PICK ? 'on' : ''}">${d}</span>`).join('')}</div>
        <p class="small" style="margin:6px 0 0">Strict parser: at most 4,096 bytes, exactly one integer field <code>starter_id</code>, no duplicate keys, a known local ID.</p>`
    },
    {
      n: 'Numerical refinement', who: 'environment', text: `
        <h4>A fixed, bounded classical optimizer</h4>
        <p>Every starter is refined with the same bounded 25-trial optimizer (the initial lens counts as a trial). Physically invalid updates are rejected; glass, aperture and stop remain fixed. Nominal feasibility is then checked: focal length, f-number, track, throughput, MTF and geometry, rechecked at 256 pupil samples in V3.1.</p>
        <p>The classical environment performs all optimization. The model’s decision only determines <em>which</em> starter the optimizer receives.</p>`,
      fig: () => {
        let s = '';
        for (const k of [-1, 1]) {
          const e = O.zeroErr();
          e.dr = [1, -1, 1, -1, 1, -1].map(q => q * k * 0.04);
          e.dt = [0, 2, 4].map(i => k * 0.12 * O.BASE[i].t); e.dg = [1, 3].map(i => k * 0.12 * O.BASE[i].t);
          s += O.lensSVG(O.build(e), { w: 340, h: 150, col: INK, fill: 0, sensor: O.ZF + k * 0.5 }).replace('<svg', '<svg style="position:absolute;inset:0;opacity:.28"');
        }
        return `<div style="position:relative">${s}${O.lensSVG(O.NOM, { w: 340, h: 150, col: GOLD, fill: 0.14, sensor: O.ZF, rays: true })}</div>
        <dl class="kv" style="margin-top:12px"><dt>Trials</dt><dd>25 (including initial lens)</dd><dt>Sensor</dt><dd>± 0.50 mm</dd><dt>Radii</dt><dd>± 4%</dd><dt>Thicknesses / gaps</dt><dd>± 12%</dd><dt>Fixed</dt><dd>glass · aperture · stop</dd></dl>
        <p class="small" style="margin:0">Faint outlines mark the corners of the refinement box. <span class="tag ill">illustrative geometry</span></p>`;
      }
    },
    {
      n: 'Manufacturing simulation', who: 'environment', text: `
        <h4>Monte Carlo builds with common random draws</h4>
        <p>Each nominally feasible refined candidate is rebuilt many times with radius, thickness, gap, decenter and tilt perturbations, followed by the profile’s refocus compensation. Draws are common across candidates and come from disjoint, purpose-keyed streams.</p>
        <p>Pass bits and optical outcomes are cached. The final V3.1 confirmation scoring comprises 77,568 optical builds across 96 briefs.</p>`,
      fig: () => {
        const rows = [['Construction', 8], ['Replication', 16], ['Qualification', 32], ['V3.1 evaluation', 128]];
        const w = 360, bh = 22, gap = 12, h = rows.length * (bh + gap) + 24, x0 = 112, sc = (w - x0 - 40) / 128;
        let svg = `<svg viewBox="0 0 ${w} ${h}" class="chart" role="img" aria-label="Draws per feasible action by stream: construction 8, replication 16, qualification 32, V3.1 evaluation 128">`;
        rows.forEach(([k, v], i) => {
          const y = 8 + i * (bh + gap);
          svg += `<text x="${x0 - 8}" y="${y + bh / 2 + 4}" text-anchor="end" class="lab">${k}</text><rect x="${x0}" y="${y}" width="${v * sc}" height="${bh}" fill="${i === 3 ? GOLD : '#8c857a'}"/><text x="${x0 + v * sc + 6}" y="${y + bh / 2 + 4}" class="val">${v}</text>`;
        });
        svg += `<line x1="${x0}" x2="${x0}" y1="4" y2="${h - 18}" class="axis"/><text x="${x0}" y="${h - 4}" class="tick">0</text><text x="${w - 40}" y="${h - 4}" class="tick" text-anchor="end">draws per feasible action</text></svg>`;
        return `<p class="chart-title">Purpose-separated draw streams</p>${svg}`;
      }
    },
    {
      n: 'Reward', who: 'cached lookup', text: `
        <h4>Rewards are looked up, not simulated, during RL</h4>
        <p>All refinement and manufacturing outcomes are precomputed and cached before hosted RL. The remote training update samples digits and reads cached rewards; Optiland does not run inside training updates.</p>
        <p>V3.1 nominal reward is 1 for a feasible pick and a graded near miss capped at 0.5 otherwise. The manufacturing-aware arm adds a bonus only on independently certified yield tiers. The historical <code>lux-selection-v2.0</code> grader instead used a continuous-yield reward (§i).</p>`,
      fig: () => `
        <p class="chart-title">V3.1 optimization reward (actual)</p>
        <div class="eq" style="white-space:normal">r = r<sub>nom</sub> + b<sub>tier</sub><br>r<sub>nom</sub> = 1 if feasible, else near-miss ≤ 0.5<br>b<sub>tier</sub> = min(0.45, 1.25 × gap) × (𝟙<sub>high</sub> − p<sub>high|feasible</sub>)</div>
        <p class="small">Bonus applies only to feasible actions on verified tiers, and only in the manufacturing-aware arm. A nominal pass always outranks any nominal failure.</p>
        <p class="chart-title" style="margin-top:14px">Primary evaluation score</p>
        <p class="small" style="margin:0">Unrestricted simulated manufacturing yield: invalid JSON and nominally infeasible picks earn zero; feasible picks score their fraction of 128 fresh passing builds.</p>`
    }
  ];

  const tabs = root.querySelector('.pipe'), panel = root.querySelector('.pipe-panel');
  tabs.innerHTML = STAGES.map((s, i) => `<button role="tab" id="pipe-t${i}" aria-controls="pipe-panel" aria-selected="${i === 0}" tabindex="${i === 0 ? 0 : -1}" class="${s.model ? 'model' : ''}"><span class="i">${String(i + 1).padStart(2, '0')}</span>${s.n}<span class="who">${s.who}</span></button>`).join('');
  let cur = 0;
  function show(i) {
    cur = i;
    [...tabs.children].forEach((b, j) => { b.setAttribute('aria-selected', j === i); b.tabIndex = j === i ? 0 : -1; });
    panel.setAttribute('aria-labelledby', 'pipe-t' + i);
    panel.innerHTML = `<div>${STAGES[i].text}</div><div>${STAGES[i].fig()}</div>`;
  }
  tabs.addEventListener('click', e => { const b = e.target.closest('button'); if (b) show([...tabs.children].indexOf(b)); });
  tabs.addEventListener('keydown', e => {
    if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return;
    e.preventDefault();
    const i = (cur + (e.key === 'ArrowRight' ? 1 : STAGES.length - 1)) % STAGES.length;
    show(i); tabs.children[i].focus();
  });
  show(0);
  // Print: render every stage in sequence.
  const pr = root.querySelector('.pipe-print');
  if (pr) pr.innerHTML = STAGES.map((s, i) => `<div style="break-inside:avoid;border-top:1px solid #ccc;padding-top:8px"><b>${i + 1}. ${s.n}</b>${s.text}</div>`).join('');
})(window.Lux);
