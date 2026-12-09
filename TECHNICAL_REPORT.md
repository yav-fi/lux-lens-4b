# Lux Lens 4B

**Capabilities Pilot Technical Report | Revised Dec 8 2026**

## a. Abstract

Lux is a reinforcement-learning environment for one optical-engineering decision: which starting lens design to refine for a camera brief. Qwen3.5-4B reads the brief, a manufacturing tolerance profile and eight candidate starters, then returns one starter ID as JSON. A fixed 25-trial Optiland refinement and Monte Carlo build simulation grade each choice on nominal specification and simulated manufacturing yield. The model selects a starter; it does not generate or optimize the prescription itself.

Earlier matched experiments (V2.3–V2.9) established that sampled GRPO could improve feasibility selection, but manufacturing-specific gains on the six-lineage development benchmark were small and uncertain. V3.0 introduced independently verified manufacturing reward tiers and demonstrated transfer on an engineered clearance challenge. V3.1 broadened the curriculum, addressed JSON formatting, and froze a separate independent confirmation panel before model training.

The final V3.1 experiment trained two rank-16 LoRA adapters for 64 matched updates (512 presentations per arm) from untouched Qwen3.5-4B. A common checkpoint at update 32 was selected on separate calibration and clearance diagnostics. On the independent 96-brief, 24-lineage confirmation panel, manufacturing-aware RL achieved **83.97% unrestricted simulated manufacturing yield**, versus 82.19% for nominal-only RL and 78.43% for untouched Qwen. The prespecified lineage-level tests found gains of **+1.78 percentage points** over nominal-only (95% CI [0.56, 3.08], p = 0.04580) and **+5.54 points** over base (+7.07% relative; 95% CI [3.77, 7.28], p = 0.00052). JSON validity reached 99.78%.

The study demonstrates a modest, statistically significant manufacturing-specific increment in simulated starter selection, beyond the effect of nominal-only training. The internal +5 and +10 percentage-point goals were not met. Alignment challenges improved most, while clearance-disagreement challenges regressed. The trained model remains 1.84 points below the deterministic physics heuristic. The result is limited to this synthetic evaluation and one matched training seed; it does not establish physical production yield, general superiority over classical methods, or focus-specific transfer. The original reserved final evaluation is distinct and remains unrun because its matching original seal and manifest have not been located. [Final scientific readout](https://github.com/yav-fi/lux-lens-4b/blob/aec4a8705ae399e3b2038ab11a7ba847cc304798/research/v31/SCIENTIFIC_READOUT.md).

## b. Chosen capability and model

The capability is manufacturing-aware starter selection for refractive camera lenses: given a specification, tolerance profile and several candidate designs, pick the one most likely to satisfy the specification after numerical refinement and simulated fabrication errors. Lens designers make related decisions early in projects. An unsuitable starting point may require more optimization or yield a fragile design.

The decision has three properties that suit RL with verifiable rewards:

- **Checkable outcomes.** Ray tracing and explicit nominal checks determine feasibility within the simulator. Monte Carlo builds estimate yield with finite-sample uncertainty; neither is a guarantee of physical manufacturing performance.
- **A meaningful contrast.** In the canonical Cooke example, the sharper starter (mean target MTF 0.574) passed 28/128 simulated builds while the less sharp one (0.529) passed 108/128. This is a counterexample to choosing the sharpest starting design, not proof that every classical heuristic is inferior.
- **A small action space.** One integer out of eight makes exhaustive offline grading practical and permits inexpensive sampled action rollouts.

**Model:** Qwen/Qwen3.5-4B, non-thinking renderer, LoRA rank 16, trained with Tinker. The small model is cheap to train and potentially inexpensive to serve. The single-digit training action allows direct calculation of a constrained policy over eight token probabilities. Unrestricted inference must still emit valid JSON; formatting is measured independently.

The capability is deliberately narrower than lens design. The model never edits a prescription; optimization and simulation are performed by the environment. The visible features include initial focal length, f-number, track length, MTF, throughput, clearances, glass sequence, lens radii, spacings, sensitivity probes and the numerical tolerance profile. The original V1 plan selected two starters. Since V2, the action is one starter, `{"starter_id": k}`, under contract `lux-selection-v2.0`. The V1 live attempt produced no useful within-group reward spread and no optimizer update.

## c. Related academic and commercial work

The literature reviewed in the original draft emphasizes generating starting points or making optimization tolerance-aware. Lux instead trains a small language model to choose among supplied starters based on outcomes after refinement and simulated manufacturing. The literature comparison is a targeted survey, not an exhaustive priority claim.

| Work | What it does | Relation to Lux |
|---|---|---|
| Côté, Lalonde & Thibault, [Optics Express 2019](https://www.bohrium.com/paper-details/extrapolating-from-lens-design-databases-using-deep-learning/812732781724434432-513); [2021 framework](https://core.ac.uk/download/442621058.pdf) | Neural networks propose starting points from lens databases and specifications. | Same decision stage; Lux ranks supplied starters using simulated manufacturing outcomes. |
| Yang, Fu & Heidrich, [Nature Communications 2024 (DeepLens)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11297943/) | Differentiable ray tracing and curriculum-based compound-lens design. | Lux retains a classical optimizer and learns which initial design to give it. |
| Dai et al., [Tolerance-Aware Deep Optics (2025)](https://arxiv.org/abs/2502.04719) | Samples manufacturing and assembly tolerances during optimization. | Lux uses tolerance simulation to grade selection rather than optimize optical surfaces directly. |
| Geng, Sun et al., [OptiAgent (2026)](https://arxiv.org/abs/2602.23761) | LLM post-training with optical rewards to generate lens prescriptions. | Closely related RL work; Lux uses a small, discrete decision and a matched manufacturing reward control. |
| Sun et al., [LensDesigner (2026)](https://arxiv.org/pdf/2609.30450) | LLM agent and retrieved seed designs for lens refinement. | Lux trains a 4B model on a single verifiable selection decision. |
| Yow et al., [AI Review 2024](https://dr.ntu.edu.sg/server/api/core/bitstreams/3d98e804-c565-4538-a77d-eea7bda6f846/content) | Review of AI for optical starting-point design. | Frames the problem that Lux addresses. |

**Commercial tools.** Ansys Zemax OpticStudio and Synopsys CODE V offer classical lens optimization and tolerancing. The original market research notes tolerance operands in OpticStudio 2024 R2 and a CODE V library of 2,400 lens models ([Astute Analytica](https://www.astuteanalytica.com/industry-report/optical-design-software-market)). LightTrans VirtualLab Fusion has also introduced AI-driven modeling tools. Lux investigates a learned ranking policy at the starter-choice stage, complementary to conventional engineering tools rather than a replacement for them.

The project's particular contribution is a verifiable manufacturing-sensitive training signal, matched nominal-only controls, and inference at the lineage level. External literature and commercial descriptions are retained from the original report and require a final citation and novelty check before publication.

## d. TAM / SAM / SOM for an API

A starter-screening API for refractive camera optics is a niche within the optical design software market. Published estimates differ by almost eightfold; the ranges and assumptions below are retained as illustrative business scenarios, not validated demand or revenue forecasts.

| Layer | Definition | Estimate | Basis |
|---|---|---|---|
| TAM | Global optical design software spend, 2025 | $280M–$2.17B | [DIResearch](https://www.marketresearch.com/Deep-Insights-Research-Co-DIR-v4285/Global-Optical-Design-Software-Research-41703261) and [WiseGuy Reports](https://www.wiseguyreports.com/reports/optical-design-software-market). |
| SAM | Refractive imaging lens design potentially accessible to a cloud API | $25M–$195M | Assume 30% of spend is refractive imaging and 30% of that is cloud-accessible given IP concerns. |
| SOM | Illustrative year-3 revenue | $2M–$3.75M (roughly $2M–$4M) | 100–150 paying teams at $20k–$25k per year, or 4,000–5,000 screened briefs at $5 per brief per team. |

**Unit economics.** At the original quoted Tinker input rate of $0.33 per million uncached tokens, a 4,096-token prompt costs about $0.00135 before output, hosting, networking and overhead. The original draft estimates roughly 2–3 CPU-minutes for eight refinements and approximately 100 builds per feasible candidate. Actual cost depends on parallelism, task difficulty, infrastructure and whether optical feature generation or verification is included. Cached benchmark grading is not the cost of a new customer's unseen task. The API cost and throughput claims therefore require separate measurements.

Camera-module manufacturers and optical design houses are potential customers. A plausible integration is a starter-ranking plugin for existing design software, not a replacement for tolerancing. Adoption requires correlation with physical yield, strong IP protection and an accuracy/latency advantage relative to engineering baselines. V3.1 does not yet beat the physics heuristic, so the commercial case is a hypothesis rather than an established product advantage.

## e. Evaluation task design and justification

Each task presents eight independent candidates, a camera brief and a provisional tolerance profile. The model makes one choice. Labels come from cached refinement and simulation, generated on purpose-separated streams. Evaluation is not performed on individual build outcomes as independent statistical units; related briefs share optical geometry and ancestry.

| Panel | Size / lineage units | Draws per feasible action | Role |
|---|---|---|---|
| Legacy development | 24 briefs, two orders, six published/reference lineages | 32 historical; fresh 32-draw rescoring | Historical development, repeatedly inspected; continuity only in V3.1. |
| V3.0 clearance supplement | 24 pools, two orders, eight synthetic templates | 32 scoring builds | Registered narrow clearance-transfer challenge; later checkpoint guard. |
| V3.1 calibration | 24 briefs, eight separate synthetic parents | 128 scoring builds | Common checkpoint selection only. |
| V3.1 confirmation | 96 briefs, 24 audited synthetic parents, six per stratum | 128 fresh scoring builds | Registered primary endpoint; completed. |
| Original reserved final | Original membership and seal not located | Original definitive protocol requires at least 100 | Separate, blocked; no final predictions or outcomes accessed. |

The six legacy lineages are Gauss, Steinheil, TOA-type wide-gap ED, Herzberger–Hoadley, Beecher–Miles and Laikin telescope triplet. V3.1 confirmation is independently generated from synthetic parents, not 24 independently sourced published designs. It contains two representative and two challenge briefs per parent; the four challenge strata are shape, alignment, clearance disagreement and profile reversal. Related layouts are checked in a coarser sensitivity grouping.

### What is measured

- **Primary V3.1 endpoint:** mean unrestricted simulated manufacturing yield. Each brief is presented in two orders with 24 independently seeded completions per order, temperature 1, top-p 1, maximum 64 tokens. Invalid JSON and nominally infeasible picks earn zero. There are 4,608 completions per arm; they are averaged within order, brief and equally weighted lineage.
- **Forced-prefix diagnostic:** normalize the eight legal digit probabilities after the common spaced JSON prefix, then evaluate expected yield conditional on nominal feasibility. This measures preference apart from format but is not the primary endpoint or a separately registered significance test.
- **Historical measures:** earlier V3.0 fixed-choice scoring normalized exact compact/spaced JSON paths; joint path coverage also measured formatting. Do not equate this with the V3.1 forced-prefix probe. Legacy unrestricted runs use eight completions per order, including archived base replies.
- **Engineering controls:** uniform random selection, maximum initial clearance, the physics heuristic and same-draw best-candidate oracle on V3.1. Earlier legacy work also used closest-to-spec and a training-only ranker. The oracle uses scoring outcomes and is an optimistic in-panel ceiling, not an available deployable selector.

### Why it measures the capability

Published reference prescriptions were checked against independent paraxial ABCD and Snell-law calculations. The historical audit reported agreement to within 1.5e-8 mm for focal length in recorded checks. MTF measurements used 128 pupil samples, with 256 near thresholds; V3.1 rechecks retained nominal labels at 256. A historical 96-design convergence audit found stable pass labels at 128 and 256. Prescription identity, normalized geometry and parent cohort checks mitigate leakage; they do not establish that all real-world lenses are independent. V3.1 freezes confirmation membership without observing model outputs or fresh scoring builds. Challenge qualification relies on physics, independent paired draws and mechanism ablations; representative briefs retain weak or absent oracle headroom.

**Known limitations.** Tolerance distributions are provisional and no external optical review is recorded. All conclusions concern simulated manufacturing. Legacy development is repeatedly inspected; its fresh oracle yield is 57.03%, and only 11/24 briefs meet the 62.5% target on fresh labels (14/24 on historical labels). V3.0 clearance is an engineered cue-learning challenge, not broad optical reasoning. The V3.1 confirmation panel is a deliberately balanced mixture of representative and challenge cases, not a random sample of industry production. Focus has no dedicated confirmation stratum. The original planned approximately 650-brief reserved evaluation was not run, and a one-ancestry inspected pilot is not a valid replacement. [Protocol](https://github.com/yav-fi/lux-lens-4b/blob/095ddcc24be178b92467c4a8ddcc86fdebfef36f/research/v31/PROTOCOL.md) · [Reserved final plan](https://github.com/yav-fi/lux-lens-4b/blob/095ddcc24be178b92467c4a8ddcc86fdebfef36f/research/v31/RESERVED_FINAL_PLAN.md).

## f. Training task design and justification

Training uses the same one-step decision, with independently qualified physical pools and randomized candidate IDs and display positions. The model receives initial optical features, not the cached refined outcomes or simulated-yield labels.

### Historical V3.0 roster

| Component | Briefs | Source |
|---|---:|---|
| Legacy qualified | 73 | Optiland Cooke triplet; published short-flint and rear-fluorite achromats. |
| Synthetic expansion | 70 | Crown-first/flint-first doublets and front-/rear-negative triplets. |
| Total | 143 | Historical uniform yield 61.37%; oracle 91.65%. |

Earlier briefs carried overlapping tags for feasibility, optimization potential, robustness, trade-offs and complete selection. 98 had replicated manufacturing contrasts, 56 had all eight starters nominally feasible and 78 met V3.0's stricter reward-tier certification.

### Completed V3.1 curriculum

| Component | Presentations per arm |
|---|---:|
| Historical briefs | 128 |
| New single-profile pools | 256 |
| New paired-profile reversal pools (64 × 2) | 128 |
| Total | 512 |
| New reward-bearing presentations | 172 |
| Historical reward-bearing presentations | 72 |
| Total reward-bearing presentations | 244 |

The frozen 64-update schedule contains eight prompt groups per update. Training pool generation targets shape error, alignment/pupil clipping, axial focus, clearance disagreement and strict profile reversals. The focus pilot produced insufficient verified reward tiers; the documented Dec 4 amendment removed the hard focus minimum without weakening optical or reward qualification thresholds. Four qualified focus pools from four parents (one verified tier) were retained. New presentations are capped at 35% per route and 50% per overlapping physical failure mode, with 35–55% of all presentations nominally informative. The roster prioritizes verified reward exposure and parent diversity.

### Why these tasks should build the capability

The cached nominal and manufacturing outcomes provide objective signals within the simulation. Nominal ties allow manufacturing reward to distinguish choices that all meet specification. Verified high/low yield tiers require a 25-point cross-tier gap on both construction and replication streams and at least 15 points on fresh 32-build qualification. The maximum paired exact McNemar p-value across cross-tier pairs enters a Benjamini–Hochberg screen at q = 0.05. Only qualified tiers receive the manufacturing bonus. The nominal-only comparator sees identical briefs, ordering, shared sampling streams, initialization and optimization settings. Both arms receive the same digit-masked syntax-loss rule; the realized adaptive weight can differ with the GRPO gradient norm.

The tier reward is a robust but coarse signal, not the exact yield of every candidate. All 244 reward-bearing groups produced a nonzero manufacturing gradient in the yield-aware arm. Candidate order and local IDs are randomized deterministically; shortcuts are mitigated, not eliminated. The spherical air-spaced doublet/triplet restriction and synthetic recipes limit scope, and the results do not establish the ability to resolve every profile reversal.

## g. Task production process

The original V2 pipeline (`python -m lux_frontier.v2 generate`, then `manufacture`) is extended by V3.1's mechanism-specific generators under `research/v31/`. Selected tasks, rosters, scoring and source fingerprints are stored in SHA-256-checked envelopes.

1. **Source and verify a reference.** Import a published or synthetic air-spaced spherical prescription: radii, spacings, catalog glass, apertures and stop. Check first-order focal length and independent rays where applicable. Audit synthetic parent geometry and cohort membership.
2. **Build a pool.** Produce eight candidate starters and a common brief: EFL, f-number, track, pupil throughput and MTF thresholds. Attach a process profile. Historical profiles include precision-fixed, standard-fixed, standard-adjusted and economy-adjusted; V3.1 adds provisional targeted profiles.
3. **Measure prompt features.** Trace initial lenses at 128 pupil samples, remeasure near thresholds at 256, and compute finite-difference sensitivity probes. These include a 50 µm sensor shift, 0.1% front-radius change and 10 µm front-element decenter.
4. **Refine every starter.** Apply the same bounded 25-trial optimizer (including the initial lens); sensor ±0.50 mm, radii ±4%, thicknesses/gaps ±12%. Glass, aperture and stop remain fixed. Physically invalid updates are rejected.
5. **Check nominal feasibility.** Verify focal length, f-number, track, throughput, MTF and geometry. V3.1 rechecks retained labels at 256 pupil samples.
6. **Simulate builds.** Use common random draws across candidates, with disjoint purpose-keyed streams: eight construction, 16 replication, 32 qualification and 128 V3.1 evaluation draws per feasible action. Inject radius, thickness, gap, decenter and tilt perturbations and apply the profile's refocus compensation. Cache pass bits and optical outcomes.
7. **Qualify and freeze.** Use physics-only challenge criteria and independent streams, audit membership and geometry, verify reward tiers, balance the curriculum and seal model-blind evaluation membership before remote execution.

| Task type | Sourcing and qualification |
|---|---|
| Representative | Physically valid briefs, kept even with limited headroom. V3.1 reserves two per confirmation parent. |
| Legacy challenger | Feasible pairs with replicated ≥25-point yield differences straddling the 62.5% target in the historical design. |
| Synthetic expansion | Four train-only doublet/triplet forms; verified nominal labels and replicated contrasts. |
| V3.0 clearance | Eight synthetic glass/stop templates, narrow air-clearance variation; ≥2 feasible candidates and qualified paired gap. |
| V3.1 shape, alignment and focus | For nominated optical mechanisms, ≥60% of fragile failures are optical, and the nominated ablation rescues at least four and half of these; paired gap ≥15 points, exact p ≤0.05 on fresh qualification. |
| V3.1 clearance disagreement | A nominally feasible starter outperforms the maximum-initial-clearance feasible candidate; qualified paired gap and fresh test. |
| V3.1 profile reversal | Same physical pool, fits and requirements; disjoint best sets across streams, same feasible pair reverses by ≥15 points in both directions with fresh qualification. |

Ablations separately remove radius/thickness, decenter/tilt, or gap errors, or replace limited refocus with near-continuous refocusing. Causes may overlap. Post-refinement focus scouts use their own draw namespace; they do not replace independent qualification. A cloud CPU worker augmented the Mac during V3.1 generation after a ten-proposal cross-platform parity check (project execution record). The final confirmation scoring comprises 77,568 optical builds across 96 briefs.

### Harbor packaging

The [V2 exporter](https://github.com/yav-fi/lux-lens-4b/blob/095ddcc24be178b92467c4a8ddcc86fdebfef36f/lux_frontier/v2/artifacts.py) writes `instruction.md`, `task.toml`, a Python 3.12 slim Dockerfile, a copied `tests/grading.py`, hidden cached outcomes, `tests/test.sh` and an oracle `solution/solve.sh`. Earlier local verifier examples produced 0.940625 for a correct Beecher–Miles choice and zero for a malformed reply. The generic exporter grades the historical continuous-yield contract; V3.1 training uses the distinct nominal-plus-certified-tier reward described below. A release task bundle must clearly specify phase, prompt representation, hidden labels and reward semantics, and be checked against the final V3.1 task definitions. No completed 20+ environment release ZIP or full Docker/Harbor verification is established by the reviewed commit. Do not treat the exporter itself as proof of the required deliverable.

### Throughput and interactive visualization

The original V2.3 sweep generated 80 briefs in 899 wall-seconds on seven workers; historical 128- and 256-sample median measurement times were 0.311 and 0.508 CPU-seconds. V3.1 required targeted qualification and additional compute, so those earlier timings are not a universal cost estimate.

Ava's [interactive site](https://github.com/yav-fi/lux-lens-4b/blob/095ddcc24be178b92467c4a8ddcc86fdebfef36f/site/index.html) adds a live 2D meridional Snell-law ray trace of a Cooke triplet, a six-station episode walkthrough, tolerance controls and 64 illustrative browser builds, ray fans, and a reward/advantage visualization. It is an educational companion, not a reproduction of the research simulator. Its eight V1 development briefs use a 0.90 illustrative target; its browser factory uses an RMS spot-size proxy (1.25× nominal + 2 µm) rather than the real Optiland MTF and full feasibility checks. Its eight-sample GRPO example and continuous-yield reward illustrate older concepts; V3.1 uses 64 sampled digits, importance correction, certified tier bonuses and masked syntax loss. Browser-generated yields must never be presented as experimental measurements.

## h. Final checkpoint performance, RL setup and statistics

### Registered independent confirmation (V3.1)

| Arm | Unrestricted simulated yield | JSON validity | Nominally feasible per attempt |
|---|---:|---:|---:|
| Untouched Qwen | 78.43% | 95.23% | 89.50% |
| Nominal-only RL | 82.19% | 99.89% | 92.27% |
| Manufacturing-aware RL | **83.97%** | **99.78%** | **92.80%** |

| Comparator | Absolute gain | Relative gain | 95% CI (pp) | Paired p |
|---|---:|---:|---:|---:|
| Nominal-only RL | +1.78 pp | +2.17% | [0.56, 3.08] | 0.04580 |
| Untouched Qwen | +5.54 pp | +7.07% | [3.77, 7.28] | 0.00052 |

Both prespecified comparisons passed. The gain over nominal-only narrowly clears p ≤ 0.05, and the confidence intervals are below the internal +5 and +10 percentage-point targets. The relative gain over untouched Qwen exceeds 5%; the point gain is also above five points, but the interval does not establish a gain greater than five points. The p-values test improvement over zero. JSON validity exceeded the 96% target. These are fixed-model-pair results on a synthetic confirmation panel, not estimates of retraining-seed variability.

### Mechanisms and sensitivity

| Subset | Base Qwen | Nominal RL | Manufacturing RL | Gain vs nominal (pp) |
|---|---:|---:|---:|---:|
| Representative subset (48 briefs) | 91.12% | 92.31% | 94.37% | +2.06 |
| Shape challenges | 79.10% | 85.39% | 87.15% | +1.76 |
| Alignment challenges | 69.82% | 80.59% | 91.06% | +10.47 |
| Clearance-disagreement challenges | 41.94% | 44.13% | 37.07% | −7.06 |
| Profile-reversal challenges | 72.05% | 78.14% | 78.97% | +0.83 |
| Shape, full stratum | 85.28% | 88.74% | 90.45% | +1.71 |
| Alignment, full stratum | 79.60% | 87.04% | 93.07% | +6.03 |
| Clearance disagreement, full stratum | 67.15% | 67.54% | 66.30% | −1.24 |
| Profile reversal, full stratum | 81.67% | 85.44% | 86.06% | +0.62 |

These subset results are descriptive. Sixteen parent effects were positive and eight negative (SD 4.23 pp). All four leave-one-challenge-stratum-out contrasts stayed positive: +1.77 without shape, +0.67 without alignment, +3.24 without disagreement and +1.73 without reversal. Coarser power-layout/stop grouping gave +2.24 points across 21 groups (95% CI [0.64, 4.02], p = 0.01324), a sensitivity check on the same observations. Systematic identification of the nominated profile-specific winner was not established: unrestricted winner selection was 9.90% for manufacturing-aware, 11.11% nominal-only and 11.63% base. There is no dedicated focus confirmation stratum.

### Formatting, feasibility and selection

Unrestricted expected yield equals the product of probability of valid JSON, probability of feasibility given validity, and conditional yield among feasible replies. The table gives arithmetic contributions averaged over all six replacement orders; it is not causal mediation analysis.

| Contrast | Formatting | Feasibility given validity | Yield among feasible | Total (pp) |
|---|---:|---:|---:|---:|
| Manufacturing vs nominal | −0.09 | +0.56 | +1.31 | +1.78 |
| Manufacturing vs base | +3.79 | −0.86 | +2.61 | +5.54 |

Forced-prefix feasible-conditional yield was 87.60% for base, 88.75% nominal and 89.97% manufacturing-aware (+1.22 points vs nominal). This corroborates a modest selection effect apart from syntax. The representative forced-prefix scores were near ceiling. The overall gain over base is partly formatting-related; the more informative control for manufacturing-specific learning is the matched nominal-only arm.

### Engineering controls and legacy continuity

| Comparator on V3.1 confirmation | Simulated yield | Manufacturing-aware minus comparator |
|---|---:|---:|
| Uniform random | 69.23% | +14.74 pp |
| Maximum initial clearance | 65.80% | +18.17 pp |
| Physics heuristic | 85.81% | −1.84 pp |
| Same-draw best-candidate oracle | 98.49% | −14.53 pp |

The deterministic heuristic combines normalized focal-length and f-number deviations, track/MTF/pupil penalties and initial sensitivity probes. Its superiority in this comparison is descriptive; the trained model has not established superiority over the heuristic or classical optical optimization. The same-draw oracle is optimistic because it selects on observed scoring outcomes.

| Legacy arm (24 development briefs) | Historical yield | Fresh yield | Historical threshold pass | Fresh threshold pass |
|---|---:|---:|---:|---:|
| Untouched Qwen | 40.58% | 37.91% | 38.54% | 27.08% |
| Nominal-only RL | 47.67% | 45.05% | 45.83% | 31.51% |
| Manufacturing-aware RL | 48.38% | 45.75% | 48.18% | 32.55% |

The +0.71/+0.70-point lead over nominal on historical/fresh labels is modest. Across five legacy contrasts, feasible-conditional yields were 67.47/70.34/70.69% historically and 55.27/60.12/60.08% on fresh draws for base/nominal/manufacturing. The same predictions are rescored, so this comparison measures sensitivity to simulation draws. The legacy panel is exploratory and was not used to select V3.1's checkpoint.

### Results across earlier experiments

| Version | Change tested | Historical finding |
|---|---|---|
| V2.3 | First matched pilot, six updates | Binary pass 20/48 both trained arms vs 21/48 base. |
| V2.4 | Three training ancestries, six updates | Fixed-choice yield 48.79% vs 44.11% base. |
| V2.5 | 40 steps, yield/nominal/random reward | Fixed-choice 47.97/49.15/20.93% vs 44.11% base. |
| V2.6 | 143 briefs, 12 samples/group, hotter sampling | Yield 49.74% vs 49.76% nominal; optical arms stalled at 19 updates. |
| V2.7 | Soft-target cross-entropy on digit | Diagnostic precursor, not the final RL method. |
| V2.8 | Sampled digit GRPO with uniform exploration | Unrestricted 48.93% vs 40.58% base (+8.34 pp); +2.44 vs nominal. |
| V2.9 | Extend matched recipe to 108 updates | At 36/72/108, unrestricted gains vs base +8.23/+7.74/+7.55 pp; vs nominal +1.52/+2.41/+2.94 pp. |
| V3.0 | Certified tier bonus and clearance transfer panel | +15.18 pp fixed-choice feasible-conditional clearance gain vs nominal (p = 0.0078); fresh legacy unrestricted +2.33 vs nominal and +5.53 vs base. |
| V3.1 | Diverse mechanisms, syntax loss, independent confirmation | +1.78 pp vs nominal and +5.54 pp vs base on the new panel; frozen update 32. |

Earlier legacy gains are not interchangeable with V3.1 confirmation yields; prompt representations, cohorts and scoring streams differ. The V3.0 challenge is narrow and does not establish broad capability. V2.8's historical fixed-choice and unrestricted results also have distinct estimands.

### RL setup (actual V3.1)

| Setting | Value |
|---|---|
| Base / initialization | Qwen/Qwen3.5-4B, non-thinking renderer, seed 17; rank-16 LoRA for both arms. |
| Optimizer | Adam, learning rate 2e-5, gradient norm clip 1.0. |
| Dose | 64 updates × eight groups; 512 presentations per arm, 64 action draws per group. |
| Action and exploration | Forced spaced JSON prefix, eight legal digit probabilities normalized at T = 2; behavior μ = 0.6π_old + 0.4U₈. |
| Advantage / loss | Reward minus mean of other 63 draws; no SD scaling. Loss = −mean[Aᵢ πθ(aᵢ)/μ(aᵢ)] + 0.025 KL(U₈‖πθ), one snapshot per update. |
| Nominal reward | 1 for feasible; graded near miss capped at 0.5 otherwise. |
| Manufacturing bonus | min(0.45, 1.25 × certified gap) × (high-tier indicator − feasible high-tier fraction), applied only to feasible actions on verified tiers, manufacturing arm only. |
| Auxiliary syntax | Two rows/update, independently uniform teacher-forced digit; digit/prompt positions masked. Weight ≤0.1 and output-logit gradient norm bound ≤25% of GRPO norm; parameter-space bound not established. |
| Checkpoints | Optimizer recovery every eight updates; matched optimizer and sampler milestones 32/48/64; selected portable adapters at 32. |
| Primary inference | Unrestricted temperature 1, top-p 1, 64 tokens; 24 completions per order for confirmation; forced-prefix diagnostic. |

The nominal pass outranks any nominal failure even with the capped bonus. Cached labels supply RL rewards without ray tracing inside the remote update. Training is genuine sampled importance-corrected policy optimization on a constrained eight-action policy; the syntax term is auxiliary supervised formatting, not optical answer supervision. This differs from the older general-purpose `grading.py` continuous-yield contract and the illustrative website GRPO example.

### Checkpoint selection and statistical method

| Matched update | Nominal calibration yield | Manufacturing calibration yield | Pooled calibration | Manufacturing clearance conditional |
|---|---:|---:|---:|---:|
| **32 (selected)** | 92.97% | 95.57% | **94.27%** | 97.76% |
| 48 | 83.33% | 95.57% | 89.45% | 98.23% |
| 64 | 87.18% | 76.00% | 81.59% | 96.97% |

The registered rule requires ≥96% calibration validity in both arms and ≥96.4249% manufacturing-arm clearance conditional yield, then chooses the earliest common dose within one point of the best mean calibration yield. All three doses met the guards, so update 32 was chosen before independent model confirmation. Later calibration deterioration despite stronger training-window scores is consistent with weaker held-out performance but does not establish its cause. Training pool composition differs between windows.

| Training window | Nominal policy yield | Manufacturing policy yield | Manufacturing gradient L1 per group |
|---|---:|---:|---:|
| 1–32 | 74.01% | 75.76% | 0.02141 |
| 33–48 | 76.55% | 77.29% | 0.02596 |
| 49–64 | 77.17% | 80.52% | 0.02542 |

The 24-lineage test flips paired lineage differences with 199,999 seeded Monte Carlo sign configurations and plus-one correction, assuming symmetry; the two-sided nominal comparison must be positive and pass 0.05 before testing against base. The interval uses 10,000 bootstrap replicates resampling parents within strata. Inference is across parent designs for the fixed selected model pair and does not capture variation across training seeds. The original reserved final plan instead has a binary pass endpoint and different inference; it remains blocked and must not be conflated with completed confirmation.

**Reproduction.** The [scientific readout](https://github.com/yav-fi/lux-lens-4b/blob/aec4a8705ae399e3b2038ab11a7ba847cc304798/research/v31/SCIENTIFIC_READOUT.md) and [reproduction notes](https://github.com/yav-fi/lux-lens-4b/blob/aec4a8705ae399e3b2038ab11a7ba847cc304798/research/v31/REPRODUCTION.md) describe the frozen inputs and recovery amendments. The selected portable adapters use pinned Qwen revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`. Both have 402 portable tensors checked bit-for-bit against the converted factors. The trained rank is 16; 24 fused Q/K/V projections are represented at rank 48 to preserve exact deltas and scale. Local compatibility verification is not proof of bitwise hosted inference reproducibility.

## i. Deep dive: the Cooke robustness contrast

The historical training brief `train-cohort000-contrast-spec006-standard-adjusted` illustrates the problem: starter 6 has higher mean initial MTF (0.574 vs 0.529), but passed only 28 of 128 fresh simulated builds versus starter 4's 108. The V2.2 logged optimizer smoke group chose starter 6 in all eight sampled replies. This example uses the earlier V2 grading contract and is not a newly sampled V3.1 trajectory. Whether this exact task is among the final selected 512 presentations should be verified from the frozen roster before describing it as a V3.1 training example.

### i. Task description

The model receives a Cooke-triplet camera brief, the standard-adjusted profile and eight starters. It returns `{"starter_id": k}`. The environment looks up the bounded 25-trial refinement, nominal results and simulated build outcomes.

### ii. Grading methodology

Under the historical `lux-selection-v2.0` continuous-yield contract:

1. Accept at most 4,096 bytes of strict JSON with exactly one integer field `starter_id`, no duplicate keys, and a known local ID. Invalid response earns zero.
2. Check cached refined-lens nominal feasibility. A failure receives 0.04 × its near-miss score (near-miss capped at 0.5).
3. For feasible picks, reward = 0.05 + 0.95 × fraction of passing builds on the requested phase. Binary success requires nominal feasibility and yield ≥62.5% for this brief.

Both candidates are nominally feasible. The nominal-only reward gives both 1.0. Under the historical continuous-yield grading the choices differ; V3.1 applies its separate certified tier bonus only if the task passes its reward-tier qualification.

### iii. Data and tools in the environment

| Element | Rationale |
|---|---|
| EFL/f-number tolerances, track, throughput and yield target | Define nominal and manufacturing requirements. |
| Field/wavelength/slice/frequency MTF table | Defines imaging quality; off-axis failures can expose fragility. |
| Fixed refinement bounds and 25 trials | Shows how much a near-miss starter can be improved. |
| Standard-adjusted profile | Radius σ 0.0007; thickness ±0.01 mm; gap ±0.008 mm; decenter σ 0.007 mm; tilt ±0.028°; refocus ±0.12 mm in 0.015 mm increments. |
| Initial metrics, glass/air clearance | Visible numerical cues to feasibility and manufacturing sensitivity. |
| Full prescription | Glass, signed radii, thickness/gap, apertures, stop provide structural information. |
| Sensitivity probes | Initial changes in MTF and EFL under standardized perturbations. |
| Hidden Optiland optimizer and simulator | Compute and cache the label; not exposed to the model or used as model tools. |

### iv. Golden reference trajectory (oracle reconstruction)

1. Render the historical physics prompt for the frozen candidate order.
2. Reference action: `{"starter_id": 4}`. No model reasoning trace is available because the policy is non-thinking. The explanation that margins and sensitivity matter is an investigator annotation, not model-emitted reasoning.
3. Parse valid JSON and known ID; cached 25-trial refined starter passes nominal requirements.
4. Training-phase outcome is 8/8 builds passing; construction likewise 8/8.
5. Historical reward is 1.0; binary success.

This is a grader-checked reference solution reconstructed from the original draft, not evidence of an actual recorded successful model completion. A logged, human-verified success trace from the final training or evaluation receipts should be substituted or appended before claiming that requirement is fulfilled.

### v. Failure trajectory and analysis

1. Render the same prompt in the V2.2 logged smoke group.
2. All eight sampled actions choose `{"starter_id": 6}`. Parse and nominal checks pass. Higher initial MTF is a plausible explanation for the bad choice, not observed model reasoning.
3. Training-phase builds: 1/8 pass; construction: 3/8 pass. Fresh paired builds: 28/128 (21.9%, Wilson 95% CI 15.6–29.8%) versus starter 4's 108/128 (84.4%, 77.1–89.7%). All 80 discordant builds favor starter 4 (historical exact paired p = 1.65e-24). Most failures were off-axis MTF violations, according to the historical record.
4. Historical reward 0.16875; binary failure. Identical group rewards yield zero centered advantage, motivating the later explicit exploration mixture.

### vi. Score breakdown

| Rubric item | Golden ID 4 | Failure ID 6 |
|---|---|---|
| Valid JSON / known ID | Pass | Pass |
| Refined nominal requirements | Pass | Pass |
| Historical training-phase yield (8 draws) | 8/8 = 100% | 1/8 = 12.5% |
| Meets 62.5% target | Yes | No |
| Historical continuous reward | 1.0 | 0.16875 |
| Regret vs best on this phase | 0 | 0.83125 |

## j. Reflection

### Choice of capability

**What worked.** Starter selection supports inexpensive discrete rollouts and verifiable optical labels. Matched reward arms exposed the difference between learning nominal feasibility and learning manufacturing robustness. V3.1 improved over untouched Qwen by 7.07% relative and over nominal-only RL by 2.17% relative on independent confirmation. The forced-prefix probe and arithmetic decomposition support a manufacturing-specific increment, although its magnitude is small and uncertainty remains.

**What did not.** The physics heuristic still scores 85.81% compared with 83.97% for the trained model. Alignment improves strongly but clearance disagreement regresses; nominated profile-specific winner recognition is not established. The simulator uses synthetic provisional tolerances, and the training forms cover a narrow optical domain. The benchmark does not establish the economic value of an LLM in a commercial optical workflow.

### Choice of training and evaluation curricula

Earlier iterations revealed gradient starvation in unconstrained 8–12-sample groups and repeated use of the small legacy panel. The explicit uniform exploration mixture and tier reward preserved a live manufacturing gradient in every reward-bearing V3.1 group. The shared syntax objective improved format stability. Independent calibration and confirmation separate selection from evaluation, while lineage-level inference limits inflation from related cases. Mechanism qualification and extra CPU generation enabled the full 512-slot curriculum. The focus amendment reflects limited achievable verified signal rather than weakening physical thresholds. The reserved original final panel could not be located with its matching seal; this is a deliverable/provenance gap, not a failed independent V3.1 result.

### How the outcome could have been better with the same budget and time

1. Use the single-digit sampled GRPO objective and matched controls earlier; prioritize independent evaluation lineages over repeated development diagnostics.
2. Obtain optical-domain review of tolerance ranges, geometry and yield criteria before bulk simulation. Calibrate with real production evidence where available.
3. Build informative contrasts across error modes earlier, emphasizing tolerance-weighted cues and reversals. Refine rewards within verified tiers without replacing reliability with noisy single-draw rankings.
4. Preserve original final manifest/seal, complete Harbor packaging and curate inspectable trajectories throughout the work, rather than reconstructing deliverables at the end.
5. As future research, test deterministic or constrained candidate selection on a new frozen panel, profile-aware numerical features, and a model/heuristic hybrid. The aim is to surpass the physics heuristic while retaining manufacturing-aware learning, not to change the registered V3.1 result. Replicate across training seeds and independent physical designs.

**Claim boundary.** Supported: simulated yield improvement on the registered synthetic panel for one frozen matched pair. Suggestive: transfer of alignment-related discrimination and selection beyond formatting. Unsupported: universal optical robustness, focus-specific transfer, systematic tolerance reversals, physical production yield, superiority over the physics heuristic, and repeatability across training seeds. Model training is complete; these are next steps rather than additional results.

## k. Spend analysis

The original draft itemizes application-accounted estimates and quotes; they are not a reconciled provider invoice. V3.1 completed at a recorded uncached token reservation of **$37.01** (not a verified billed amount), under its $60 cap. Cloud CPU generation ran and the VM was reported shut down after import; the last supplied estimate was $5.90 at 8:03 PM ET on Dec 4, not the final invoice. Earlier local-only CPU had no incremental cloud charge.

| Date | Item | Amount / status |
|---|---|---|
| Nov 23–24 | V1 optimizer attempt | $0.40 conservative estimate |
| Nov 24 | V1 untouched baseline | Not logged |
| Nov 25–26 | V2.2 exploration | $1.42 application accounting |
| Nov 26 | V2.2 optimizer smoke + reserve | $0.31 application accounting |
| Nov 26 | V2.3 untouched baseline | $0.11 application accounting |
| Nov 26 | V2.3 matched pilot | $3.43 application accounting |
| Nov 26 | V2.3 Cooke fixed-choice probe | $3.57 application accounting |
| Nov 26 | V2.3 development fixed-choice probe | $5.27 application accounting |
| Nov 26 | V2.4 matched arms and evaluation | $7.17 application accounting |
| Nov 29–30 | V2.6 training tokens | $51.55 accounted estimate |
| | Historical logged subtotal | $73.23 (includes estimates/reserves) |
| Nov 29 | V2.5 matched run | $80.57 quote; cap $110.67; actual not reconciled |
| Nov 30 | V2.6 evaluation | Not logged |
| Dec 1 | V2.7 diagnostic | $3.60 quote; execution/spend not reconciled |
| Dec 1 | V2.8 full development | $6.50 quote; actual not reconciled |
| Dec 1–2 | V2.9 extended matched run | $11.22 projection; actual not reconciled |
| Dec 2–3 | V3.0 matched run | ~$6.50 estimate; $12 cap |
| Dec 4–5 | V3.1 matched training | $7.21 uncached reservation component |
| Dec 4–5 | V3.1 calibration and legacy/development | $5.42 uncached reservation component |
| Dec 5 | V3.1 independent confirmation | $24.38 uncached reservation component |
| | V3.1 token total | **$37.01**; no repeated paid inference during recovery |
| Dec 4 | Second CPU host | $5.90 interim estimate; $20 cap; final charge outstanding |
| | Checkpoint storage | Free-tier count limit encountered in V2.9; actual billed storage not reconciled |

The pilot budget is $500, with the original planned allocation of $200 training, $100 simulation, $50 evaluation/storage and $150 reserve. Recorded reservations and estimates support planning within that envelope, but mixed accounting conventions and missing charges prevent an authoritative cumulative spend figure. Reconcile Tinker and GCP billing and any other charges before submission. No reserved final evaluation spend has been incurred according to the project record.

## l. External resources referenced

| Resource | Use |
|---|---|
| [Optiland documentation](https://optiland.readthedocs.io/en/stable/api/api_wavefront.html) | Ray tracing, MTF, Cooke and other references. |
| [Tinker loss functions](https://tinker-docs.thinkingmachines.ai/tinker/losses/), [custom losses](https://tinker-docs.thinkingmachines.ai/tinker/losses/custom/) | Importance-corrected GRPO and diagnostic cross-entropy. |
| [Tinker model pricing](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/), [storage](https://tinker-docs.thinkingmachines.ai/administration/checkpoint-storage-pricing/), [checkpoints](https://tinker-docs.thinkingmachines.ai/tinker/howto/checkpoints/) | Quotes, storage recovery, checkpoint preservation. |
| [Tinker adapter deployment](https://tinker-docs.thinkingmachines.ai/cookbook/deployment/lora-adapter/) | Raw adapter export and portable conversion. |
| [Harbor task guide](https://github.com/harbor-framework/docs/blob/main/guides/creating-tasks.mdx) | Task layout and verifier contract. |
| [Achromat Table 11](https://optics.udjat.nl/achromats.html); [Telescope-optics Table 12](https://telescope-optics.net/semiapo_and_apo_examples.htm) | Published reference prescriptions. |
| [US2487873](https://patents.google.com/patent/US2487873A/en); [US4877318](https://patents.justia.com/patent/4877318) | Herzberger–Hoadley and Beecher–Miles development references. |
| [Edmund Optics Zemax catalog](https://www.edmundoptics.eu/products/services/zemax-catalog/); [Photonium corpus](https://photonium.ai/research/the-photonium-patent-corpus/index.html) | Surveyed further sources. |
| [GCP compute](https://cloud.google.com/products/compute/pricing/general-purpose?hl=en), [disk](https://cloud.google.com/compute/disks-image-pricing), [IAP](https://docs.cloud.google.com/iap/docs/using-tcp-forwarding) | Second CPU host pricing and hardening. |
| Related work and market sources in c/d | Positioning and illustrative market sizing. |

## m. Tools, services and libraries

| Category | Used |
|---|---|
| Model and training | Qwen/Qwen3.5-4B; Tinker, Tinker Cookbook and non-thinking renderer (exact versions in uv.lock). |
| Optics | Optiland 0.6.3, NumPy 2, independent ABCD and Snell-law checker in `lux_frontier/v2/validation.py`. |
| Tokenizer and portable adapter | Transformers 5.12.1, PyTorch (pinned lock), PEFT 0.18.1, safetensors, pinned tokenizer/chat template. |
| Contracts and provenance | Pydantic 2, SHA-256 checked envelopes, deterministic seeds, source fingerprints. |
| Packaging / testing | Python 3.12 in release run, uv.lock, setuptools, pytest, Ruff, offline smoke checks. |
| Harbor | Task directory exporter, Python 3.12 slim Docker base. |
| Analysis and demonstration | Matplotlib, jq, local replay assets; `site/index.html` uses JavaScript, Canvas/SVG and a simplified independent 2D tracer. |
| Infrastructure | Mac and GCP CPU host for optical work, Tinker hosted training and inference, GitHub. |
| Statistics | Exact paired McNemar, Wilson intervals, BH screening, stratified cluster bootstrap, paired sign-flips, Holm for the original distinct final plan. |

## n. System diagram

```mermaid
flowchart TD
    P["Optical task production · Mac + GCP CPU<br/>Source and audit parents · 8 starters per brief<br/>25-trial Optiland refinement · nominal checks<br/>Paired simulation draws · certify tiers · hash and freeze"]
    T["Training roster<br/>512 presentations per arm<br/>244 verified reward-bearing groups"]
    C["Calibration + clearance<br/>24 calibration briefs<br/>24 historical clearance pools"]
    I["Independent confirmation<br/>96 briefs · 24 synthetic parents<br/>128 fresh scoring builds per feasible ID"]
    N["Nominal-only RL<br/>64 updates · rank-16 LoRA<br/>64 digit draws/group + syntax loss"]
    M["Manufacturing-aware RL<br/>Identical schedule and optimizer<br/>+ verified yield-tier bonus"]
    S["Matched checkpoint selection<br/>Evaluate 32 / 48 / 64 on calibration + clearance<br/>Freeze common update 32"]
    E["Three-arm independent evaluation<br/>Untouched Qwen + both selected adapters<br/>Unrestricted yield · forced-prefix diagnostic<br/>Paired lineage sign-flips · stratified bootstrap"]
    A["Archive and report<br/>Portable adapters + hashes · receipts · frozen data<br/>Scientific readout · Harbor packaging / public release"]
    P --> T & C & I
    T --> N & M
    N --> S
    M --> S
    C --> S
    S --> E
    I --> E
    E --> A
```

*V3.1 system diagram: frozen optical data, matched training, calibration selection, independent confirmation and archive.*

**Figure 1. Actual V3.1 workflow.** The optical generation/refinement and scoring builds run before remote model training; the remote RL loop samples digits and uses cached rewards. Calibration selects the common checkpoint. Independent confirmation uses the selected frozen samplers, never choosing the checkpoint. The browser walkthrough is illustrative and separate from the experiment. The generic Harbor verifier implements the historical grading contract; task packaging needs an explicit V3.1 reward mapping where appropriate.

## o. Appendix

### Code and final artifact status

Repository: [github.com/yav-fi/lux-lens-4b](https://github.com/yav-fi/lux-lens-4b). Reviewed snapshot: [`095ddcc`](https://github.com/yav-fi/lux-lens-4b/commit/095ddcc24be178b92467c4a8ddcc86fdebfef36f), including the scientific archive commit [`aec4a87`](https://github.com/yav-fi/lux-lens-4b/commit/aec4a8705ae399e3b2038ab11a7ba847cc304798) and new website. The original report's snapshot `3b8640f` predates the results and website. The repository has an MIT license; root README still contains only the project name at the reviewed snapshot. All final deliverables should carry the appropriate licensing and permanent links.

| Artifact | Status / required next action |
|---|---|
| Selected model | Both update-32 native and portable adapters archived locally. Publish permanent artifact links with checksums and pinned base revision. |
| Reproduction archive | `outputs/v31/release/v31-update32-reproduction.tar` and `.sha256` described in repository. Reportedly verified from a clean extraction; public permalink not established. |
| Training / evaluation tasks ZIP | Export all required tasks with frozen prompt/scoring semantics and verify the bundle. No completed public ZIP established by reviewed repository. |
| Reproduction instructions | `research/v31/REPRODUCTION.md`, protocol and source; add root README and permanent links. Full task-generation reproduction also needs additional local proposal/replay traces outside the closed-study archive. |
| Sample task evidence | Historical Cooke reference and failure example above; verify actual frozen roster membership and provide raw task and genuine logged success/failure traces. |
| Separate logbook PDF | Required separately. Appendix below is only a reconstructed research chronology, not the complete signed-off team logbook. |
| Original reserved final evaluation | Blocked pending authentic original seal and manifest. V3.1 independent confirmation is already complete. |

The closed archive preserves raw/portable adapters, frozen data, selected checkpoint identities, training journals, evaluation receipts, tokenizer and source. To reproduce the offline scientific readout using the actual archive in an empty workspace:

```sh
shasum -a 256 -c v31-update32-reproduction.tar.sha256
tar -xf v31-update32-reproduction.tar
uv sync --frozen --extra training
env PYTHONPATH=. HF_HUB_OFFLINE=1 \
  HF_HUB_CACHE=.cache/huggingface/hub \
  MPLCONFIGDIR=.cache/matplotlib \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -B -m research.v31.release.readout
```

See [REPRODUCTION.md](https://github.com/yav-fi/lux-lens-4b/blob/095ddcc24be178b92467c4a8ddcc86fdebfef36f/research/v31/REPRODUCTION.md) for the distinct requirements of exact closed-study rescoring, full physics reconstruction and hosted re-training. The original freeze and export/report recovery amendments must be retained. This command verifies archived evidence; it does not launch paid training. Permanent download URLs and the actual task ZIP must be supplied before final release.

### Reconstructed research chronology

This chronology retains the original draft's historical entries and adds later milestones from project records and GitHub. It is not a substitute for a daily team logbook. Confirm individual contributions and days without activity with both team members.

| Date | Recorded milestone |
|---|---|
| Nov 9 | Public repository created with MIT license. |
| Nov 16 | Team met to agree on responsibilities; typed JSON contract, fixture, validation, and Optiland Cooke smoke trace. |
| Nov 18 | Collaborator reported computer logic-board failure, limiting work availability. |
| Nov 23–24 | V1 training loop and optical benchmark; untouched baseline 2/8; no optimizer step on collapsed V1 attempt. |
| Nov 25–26 | V2 single-starter contract; V2.1 curriculum; V2.2 exploration and optimizer smoke; V2.3/2.4 matched pilot and development evaluation. |
| Nov 29–30 | V2.5 matched run; V2.6 143-brief roster and gradient diagnostics. |
| Dec 1–2 | V2.7 diagnostic, V2.8 sampled GRPO and full evaluator; V2.9 extended run and storage recovery; V3.0 protocol and evaluation amendment. |
| Dec 3 | V3.0 results; V3.1 mechanism-generation pilots and oracle diagnostics. |
| Dec 4 | Focus amendment; cloud CPU parity and generation; 24-lineage confirmation frozen and scored; full 512-presentation curriculum frozen; matched run launched. |
| Dec 5 | Completed both training arms and calibration; selected update 32; adapter export and report-only recovery; independent confirmation complete; scientific archive and readout prepared. |
| By Dec 8 | Interactive educational site added in commit `095ddcc`; report reconciled to completed V3.1. |

**Source and revision note.** This version reconciles the supplied technical-report draft to the cited repository snapshot, preserving the original section sequence, historical examples, related-work survey and market assumptions. Final V3.1 numbers are from the committed scientific readout; local archive and spending claims are identified as recorded/reported rather than independently billed or rerun. No new training, simulation, or inference was conducted for this revision.
