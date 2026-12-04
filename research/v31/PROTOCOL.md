# V3.1 optical selection protocol

V3.1 compares manufacturing-aware and nominal-only sampled GRPO from the same
untouched Qwen3.5-4B checkpoint. The original legacy benchmark and V3.0 clearance
challenge retain their prompts and physical labels. The independent V3.1
confirmation panel is separate from both and from the reserved final evaluation.

## Optical generation and qualification

- The first 100 proposals are a throughput and mechanism pilot. Record every
  attempt, per-route physical and verified-pair rates, failures and ablations.
  Pilot profiles are offered to the roster only if they meet the same qualification
  rules as subsequent proposals. The separate 25-proposal diagnostic uses
  tighter EFL or pupil margins and two explicit provisional process profiles.
  Its recipes and attempts remain separately attributable.
- Use the original 25 objective trials, fixed bounds, and 128-sample pupil with
  256-sample borderline measurements. Recheck every retained nominal label at 256.
  Score comparisons on common random draws with disjoint construction (8),
  replication (16), qualification (32), and evaluation (128) purposes.
- The shape ablation removes radius and center-thickness errors. The alignment
  ablation removes rigid decenter and tilt. The axial-focus ablation replaces
  the modeled compensation with effectively continuous 1-micron refocusing and
  greater travel. The gap ablation removes air-gap errors. Hold other realized
  errors fixed. Count rescues of optical failures and geometry failures separately.
  A qualifying optical mechanism has at least 60% optical failures among the
  fragile action's failures, with at least four and at least half of those optical
  failures rescued by the nominated ablation. Multiple causes can overlap.
- A qualifying paired challenge has at least a 15-point gain and exact paired
  McNemar p ≤ 0.05 on fresh qualification draws. Clearance disagreement compares
  with the maximum initial-clearance action among the nominally feasible actions.
  A profile reversal must use the same fits and physical constraints, have
  different verified winners, and reverse the same nominally feasible pair by
  at least 15 points in each direction. The provisional profiles address
  simulated robustness under stated error processes.

## Curriculum and matched optimization

Use 512 presentations per arm over 64 updates of eight. Select 128 historical
briefs and target 64 independent new two-profile pools, giving 256 new
single-profile slots. Fill unused reversal slots with qualified singles, taking
the route with the fewest selected pools, breaking ties by the fixed route order.
Training proposals can fill a different single-profile mechanism only when its
ablation qualifies. A pool that fails the strict reversal rule can contribute
one independently verified optical profile. Confirmation strata retain their
preassigned challenge mechanisms.
Use the registered minimum of 24 reversal pools and 24 single-profile pools for
each route. Require 240 distinct new physical pools, 120 new independently
verified manufacturing-bearing presentations, and 35–55% nominally informative
presentations, with a 42% selection target. Check that each mechanism actually
supplies verified manufacturing reward and that at least one reversal contributes
opposite reward rankings under both profiles. Prioritize those reversals in
the paired-profile slots. Drop near-duplicate parent designs
identified in the audit. Present a route-balanced schedule throughout the
optimization, with deterministic matched ID and display permutations.

The nominal reward and verified V3.0 manufacturing tier reward carry over.
Require at least a 25-point cross-tier gap in both the construction and
replication streams and a 15-point minimum gap in fresh qualification. Use the
maximum exact paired test p-value across each cut's cross-tier pairs and a
Benjamini–Hochberg cutoff at q = 0.05 across the proposed cuts. Only the
manufacturing arm receives the centered bonus. Both arms optimize all groups.

Both rank-16 adapters start at untouched Qwen3.5-4B with seed 17, Adam at 2e-5
and norm clipping at 1. Draw 64 digit actions from `0.6 π_old + 0.4 U` on
each prompt with target temperature 2. Keep the leave-one-out baseline,
differentiable sample importance ratios, uniform KL of 0.025, and shared draw
streams. Each update uses the current optimizer state and just one snapshot.

For two shared rows per update, teacher-force the spaced JSON container with a
uniform independent digit. Its loss mask covers opening syntax, closing brace
and termination. The digit and prompt positions have zero syntax-loss weight.
New prompts show the numerical tolerance parameters under a common profile label.
This auxiliary loss uses the same rule for both arms, with weight at most 0.1
and a conservative upper bound of 25% of the GRPO norm in output-logit space.
Record the effective weight and both norm measurements. The bound is on output
logits. The hosted model's parameter-space Jacobian is outside that measurement.

## Checkpoint selection and model artifacts

Record both arms at updates 32, 48 and 64. Use only a separately sourced, frozen
24-brief calibration set and the previously scored V3.0 clearance
challenge as checkpoint diagnostics. Eligibility requires 96% calibration
validity in both arms and manufacturing-arm spaced-prefix conditional clearance
yield ≥ 96.4249%. Rank the eligible common doses by the mean unrestricted
calibration yield across the two arms. Select the earliest dose within one point
of the best. When no dose meets both guardrails, use all three doses in the same
ranking and report the misses.

Freeze exact selected sampler identities before confirmation. Export both
selected LoRA adapters to portable safetensors and retain their local copies
and SHA-256 receipts beyond provider expiration. Keep the base model ID and
tokenizer contract in the frozen method. Preserve all pre-V3.1 checkpoints.

## Independent confirmation

Select up to eight eligible synthetic parent lineages per challenge stratum,
equally across the shape, alignment, clearance disagreement and profile
reversal strata. Require at least six per stratum. Each parent supplies two
representative briefs and two challenge briefs. Prefer unused power-layout and
stop groups in a round robin, breaking ties by the fixed parent order.
Choose challenge briefs from physics qualification
only. Representative briefs are kept with weak or absent oracle headroom.
Do not replace a selected brief after inspecting its fresh scoring builds.

Primary outcome is unrestricted simulated manufacturing yield; malformed or
nominally infeasible replies earn zero. Use the fixed prompt, two orders, and
24 matched, independently seeded completions per order at temperature 1,
top-p 1, and a 64-token limit. Average across orders, briefs, and then equally
weighted lineages. Test positive manufacturing-aware minus nominal-only yield
at two-sided 0.05 first. If it passes, compare against untouched Qwen at the
same level. Inference assumes symmetry of paired lineage differences.
Use 199,999 seeded sign configurations with the plus-one correction, or exact
enumeration for at most 16 units. Report 95% bootstrap intervals resampling
lineages within strata. Report the coarser power-layout sensitivity, all lineage
effects, the representative set, individual mechanisms, and the effect dropping
each mechanism's challenge briefs in turn. The broad interpretation also
requires a positive forced-prefix feasible-conditional effect. Report the
original targets and the simple physical baselines alongside the p-values.

The 24 original legacy prompts retain their historical and fresh-stream scores.
The development-only 8/24 starter × 25/49 trial oracle uses separate local
output, including separate selection and winner-scoring tolerance draws.

## Execution boundary

The local method and evidence hashes must agree with the generated freeze
before any remote training or inference. Execution requires separate approval
of that exact freeze hash. The uncached token reservation cap is $60 including
retries. Check account storage capacity separately before any authorized run.
No stage reads the original reserved final evaluation panel.
