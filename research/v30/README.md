# V3.0 manufacturing-aware GRPO

Frozen December 2, 2026. V3.0 tests whether stronger, independently replicated manufacturing rewards improve feasible optical choices over a matched nominal-only GRPO arm. Both arms start from untouched Qwen3.5-4B and train for 36 updates. The legacy 24-brief development panel measures continuity with V2.8 and V2.9. A separate, prospectively screened synthetic supplement tests manufacturing discrimination on new optical lineages. [Supplementary protocol](PROTOCOL.md)

## Oracle headroom and contrast coverage

A per-brief oracle chooses the best of the eight candidates after the frozen 25-trial refinement. Its nominal ceiling is 100% on both rosters because every brief has at least one feasible candidate. The manufacturing oracle maximizes the simulated build-pass fraction. Its brief pass rate counts briefs with any feasible candidate at or above 62.5%.

| Archived benchmark | Briefs | Uniform choice yield | Oracle yield | Oracle pass | Replicated manufacturing contrasts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training | 143 | 61.37% | 91.65% | 143/143 | 98/143 |
| Legacy development | 24 | 30.00% | 57.55% | 14/24 | 5/24 |

The training roster was screened for viable choices and includes 56 briefs with all eight feasible and a replicated manufacturing contrast, 42 with both feasibility and manufacturing contrasts, 42 with feasibility variation alone by the registered contrast rule, and three without either. On development, the archived yield-aware V2.9 update-36 sampler was 8.74 pp below the unrestricted yield oracle and 11.72 pp below its pass ceiling. Those gaps are upper-end estimates because the same finite simulations pick and score the best action. Selecting on construction and scoring on the respective archived streams gives 88.24% on training and 53.26% on development. A brief with no simulated threshold pass can still have a solution under additional draws, a larger refinement budget or a different candidate pool.

Fresh 32-draw scoring on all 24 legacy briefs put the oracle at **57.03% yield and 11/24 threshold passes**. The archived maximizing choices scored 53.91% on those fresh draws. The V2.9 update-36 yield-aware unrestricted rows scored 46.32% after relabeling with the fresh simulations, leaving 10.71 pp to the same-draw oracle and 7.58 pp to the transported archived choices. Thirteen briefs had no fresh threshold pass. Four, all from the TOA-type wide-gap ED lineage, had maxima of 6.25–12.50% and evidence that every feasible candidate fell below the 62.5% target. The diagnostic uses exact one-sided binomial tests across actions within each brief and Holm correction across briefs. It identifies the four cases by ID. Solvability of the other nine remains uncertain.

On the 80 proposed training tier briefs, the fresh oracle yield was 98.20% and 79/80 briefs passed the threshold. This subset was selected for historical manufacturing separations. Its ceiling does not estimate the whole training roster. All five legacy development pairs retained their direction on fresh draws, and four retained a gap of at least 25 pp.

## Statistical power and independent transfer

The five registered development contrasts span three lineages. Their minimum possible two-sided lineage sign-flip p-value is 0.25. Even all 24 development briefs span six lineages, with a minimum of 0.03125. The five-contrast conditional endpoint is a descriptive screen.

The separate V3 panel retains all 24 attempted optical pools in eight lineages, with three pools per lineage. All 24 registered pairs kept the same direction and at least 25 pp on the disjoint 32-build scoring draws. Their fresh gaps ranged from 53.13 to 84.38 pp and averaged 66.15 pp. The simulated oracle and a rule selecting the maximum initial air clearance each averaged 100% yield on those draws. Uniform choice averaged 76.20%. The same maximum-clearance rule averaged 21.74% on legacy development, where uniform choice averaged 28.99%. This makes the supplement a clear test of an observable manufacturing cue across new designs. It is an engineered clearance challenge with a simple strong baseline. Its scores cannot establish broader optical or manufacturing reasoning.

Eight lineages give a minimum two-sided sign-flip p-value of 0.0078125. Power remains limited for the small observed V2.9 effect. At 80% target power and two-sided 5% alpha, an approximate t-based minimum detectable effect is 3.4, 5.7 or 9.1 pp under assumed between-lineage SDs of 3, 5 or 8 pp. At a 5 pp paired SD, a normal approximation requires about 22 lineages for 3 pp and 50 for 2 pp. The historical three-lineage SD at 36 updates was 5.05 pp. That estimate is unstable. Increasing completions and tolerance draws improves measurement within a lineage and cannot replace independent lineages. The historical sealed protocol specifies lineage grouping and at least 100 fresh final tolerance builds, which address simulation precision. The actual sealed panel's power is undetermined because its lineage count, contrast count and paired variance were outside the review.

## Why 36 updates

| V2.9 checkpoint | 36 | 72 | 108 |
| --- | ---: | ---: | ---: |
| Yield-aware unrestricted simulated yield | 48.81% | 48.32% | 48.14% |
| Yield-aware unrestricted yield versus untouched | +8.23 pp | +7.74 pp | +7.55 pp |
| Yield-aware minus nominal unrestricted yield | +1.52 pp | +2.41 pp | +2.94 pp |
| Yield-aware minus nominal fixed feasible-conditional yield, five contrasts | +1.98 pp | +3.09 pp | −2.83 pp |
| Yield-aware minus nominal unrestricted feasible-conditional yield, five contrasts | +1.11 pp | +0.83 pp | −2.47 pp |

V2.8 at 36 updates gave +8.34 pp unrestricted yield versus untouched and +4.48 pp unrestricted conditional yield versus nominal on the same five contrasts. The V2.9 replay at the same dose gave +1.11 pp on that conditional endpoint. Both versions share one seed and one reused development panel. Their agreement is stronger for aggregate yield than for the manufacturing-specific endpoint. Relabeling the existing samples with fresh development draws preserves the late decline in the five-contrast endpoint but removes the reversal. Unrestricted yield-minus-nominal feasible-conditional differences at 36, 72 and 108 updates were +0.74, +1.23 and +0.02 pp on fresh draws. The sign of the late result is simulation-sensitive.

The V2.9 training journals show the yield-aware policy's pre-update expected training yield increasing from 82.05% in updates 1–36 to 84.93% in 37–72 and 85.40% in 73–108. Its expected training yield conditional on feasibility on the archived contrasts rose from 88.06% to 91.47%, while its legacy development discrimination fell at 108. The journal measures in-sample choices under the tempered digit policy and its archived labels. This pattern is consistent with overfitting to the training optics or their simulated labels. It cannot distinguish those mechanisms from other effects of longer optimization.

| Yield-arm training diagnostic | Updates 1–36 | 37–72 | 73–108 |
| --- | ---: | ---: | ---: |
| Mean maximum action probability at temperature 2 | 76.13% | 77.92% | 69.19% |
| Mean distinct sampled actions per 64 draws | 7.90 | 7.88 | 7.85 |
| Replicated-pair coverage on contrast prompts | 100.0% | 100.0% | 99.0% |
| Nominal logit-gradient L1 per prompt | 0.02225 | 0.01508 | 0.01550 |
| Manufacturing logit-gradient L1 per prompt | 0.01402 | 0.00913 | 0.00805 |
| Uniform-KL logit-gradient L1 per prompt | 0.01710 | 0.01765 | 0.01641 |
| Policy mass on first displayed candidate | 10.79% | 5.10% | 3.51% |
| Policy mass on first four candidates | 47.22% | 41.38% | 41.70% |
| Nominally feasible actions in first four | 50.64% | 49.55% | 49.74% |
| Yield-maximizing action mass in first four, splitting ties | 47.29% | 49.02% | 49.04% |

These are mean norms at each prompt's digit-logit vector. They describe reward contributions before the shared model Jacobian and batch aggregation. Manufacturing signal was about 63%, 61% and 52% of the nominal signal and fell 43% from the first window to the last. The variance in gradients and the unknown alignment of their parameter-space vectors preclude attribution of the model update by these ratios. Coverage stayed high and maximum target probability eventually fell, so neither missed pairs nor progressively increasing aggregate saturation accounts for the full late regression. Candidate order affected predictions. The journals establish a growing aversion to the first row on training presentations. They do not establish that order bias caused the development decline.

V3 uses the same total prompt and update dose as V2.8. Each brief changes display half and local digit in its second presentation, with a shared complementary assignment across arms. This counterbalances two obvious position cues. It does not eliminate interactions between position, neighboring candidates and the physical data.

## Formatting and temperature

The V2.9 yield-minus-nominal unrestricted validity advantage grew from +1.82 to +5.99 pp between updates 36 and 108. The nominal arm's clean valid rate fell from 96.88% to 92.71%. The yield arm stayed at 98.70% at those endpoints. A per-order symmetric product decomposition of unrestricted yield into validity, feasibility given validity and yield given feasibility assigns the +2.94 pp overall difference at 108 to **+2.51 pp validity, +0.78 pp feasibility and −0.35 pp optical discrimination**. At 36 the corresponding contributions were +0.77, +0.51 and +0.25 pp. Exact-path mass also shifted between compact and spaced JSON. The 36-update yield arm placed 1.06% mass on the compact form and 90.33% on the spaced form.

Each V3 training brief is presented once with each permitted prefix in both arms. Prompt text, contract, likelihood machinery and credit assignment are shared. The optimizer receives reward credit on the digit alone. This reduces reliance on one forced serialization context. Whether it improves free formatting remains an empirical question. The report exposes parse errors, exact form mass, feasibility conditional on validity, and yield conditional on feasibility. No repair is applied to unrestricted replies.

Reweighting the archived V2.9 yield-arm training logits to temperature 1 raises mean maximum action probability from 76.13% to 91.01% in the first window and from 77.92% to 92.22% in the second. The exact manufacturing gradient decreases from 0.01378 to 0.00771 and from 0.00869 to 0.00179, respectively. Temperature 1.5 also weakens the manufacturing gradient on those archived logits. In the 12 V2.8 spaced-prefix sentinels, the yield arm's maximum forced-digit probability rose from 86.76% to 98.91% at temperature 1. On the contrast subset of those sentinels, feasible-conditional yield rose from 75.03% to 76.80% under the same rescaling. The raw allowed-digit mass was 99.95% after the forced spaced prefix and 0.16% after the compact prefix for those same presentations. Rescoring is a fixed-logit counterfactual. It cannot estimate how training at a lower temperature changes learned representations. V3 keeps temperature 2 for the target decision policy and preserves the temperature-1 unrestricted evaluation. Raw digit mass and target and untempered policy concentration are recorded.

## Sampled GRPO and stronger rewards

The two rank-16 adapters share seed 17, two presentation epochs, batch size up to eight, Adam at 2e-5, gradient clipping at 1, and the same per-brief random streams. For each prompt the target policy is the softmax of eight allowed digit log probabilities divided by 2. Draw 64 actions with replacement from the behavior policy `μ = 0.6π_old + 0.4U₈`. The production callback reuses V2.8's sampled group loss. For each draw, subtract the other 63 draws' mean reward and multiply by the differentiable ratio `πθ(a)/μ(a)`. A common 0.025 forward KL from uniform regularizes the policy. Every group uses one optimizer snapshot and the actual behavior probabilities. The 5% exploration floor gives any fixed pair at least a 92.6% chance of co-occurring in its group. The server's cross-entropy interface carries the signed policy gradient only at the selected digit position. The uniform weights supplied to the initial forward pass only retrieve the eight token log probabilities.

The nominal arm uses exactly V2.8's nominal reward, including its graded near misses. A nominal pass starts at 1 and nominal misses are at most 0.5. For training-only briefs with a verified split of all feasible actions into low and high yield tiers, the yield arm uses

```text
manufacturing bonus = min(0.45, 1.25 × fresh worst cross-tier gap)
                      × (high-tier indicator − feasible high-tier fraction)
```

Other actions and briefs receive zero bonus. Every high-tier action is compared to every low-tier action during qualification. The final reward gives no preference within a tier. The feasible mean bonus is zero under uniform weighting and the minimum feasible reward is at least 0.60625. Nominal feasibility therefore wins every comparison against a failure. Relative to the old 0.5 yield coefficient, a trusted 25-point gap becomes 0.3125 between tiers rather than 0.125. The cap is 0.45. Mean-centering does not force equal feasible mass after the policy starts preferring high-tier actions. Conditional evaluation measures behavior within the feasible set.

For each of 143 frozen training briefs, sort feasible actions by the sum of their two archived yields. Propose at most one cut covering every feasible action, maximizing the minimum cross-tier gap, then number of cross-tier comparisons. Require all gaps to be at least 25 pp on both the original eight construction and 16 training draws. Retest the cut on 32 fresh paired draws. Require the weakest gap to be at least 15 pp and use the largest exact paired p-value as the intersection-union p-value for the whole cut. Apply Benjamini–Hochberg at q = 0.05 across proposed briefs. Rejections retain their nominal-only contribution, and both arms train on all scheduled prompts. The cut screen is selective and favors clear separations. This limits the reward's sensitivity to smaller but real differences.

Of the 98 historically replicated contrasts, 80 admit a full feasible-action split. On fresh draws, the strongest archived pair kept the same direction in 79 of the 80 briefs and a gap of at least 25 pp in 78. The stricter all-cross-pairs qualification retained **78 briefs**, including **50 all-feasible briefs**. The median weakest certified gap was **46.88 pp**. The matched schedule therefore has 156 manufacturing-bearing presentations, 100 of them with tied nominal rewards across all eight choices. The existing training roster supplies that signal without adding synthetic training briefs. Retaining the rest of the roster preserves nominal training coverage. On the same qualified prompts and archived yield-arm logits from the first 36 updates, the proposed reward raises the exact mean manufacturing logit-gradient L1 from 0.02102 to 0.03258, about 55%. This fixed-policy replay predicts a stronger signal. V3's learned effect and how quickly its gradient decays remain unmeasured.

## Evaluation amendment

The December 2 amendment adds token-level fixed-path records, forced-prefix selection diagnostics, historical and fresh legacy scores, and lineage and coverage sensitivities. The registered supplemental primary and training recipe continue to apply. The original and amended plan hashes are recorded in the freeze. [Evaluation amendment](EVALUATION_AMENDMENT.md) · [Preservation and reproduction](REPRODUCTION.md)

## Execution and recovery

From the repository root, the following command performs both paid arms and both evaluations when the operator authorizes execution and pruning of superseded V3 recovery states.

```sh
sh research/v30/run.sh run --execute --prune-recovery
```

The two arms run sequentially. The evaluator uses up to 24 concurrent requests. It reuses untouched legacy evaluation rows and evaluates the untouched model on the new supplement. No old run or checkpoint is a training initializer. The runner verifies the frozen evidence, schedules and method hashes before opening a service client. A local lock prevents overlapping runs. Confirmed recovery points are written every six updates, with a 48-hour TTL for intermediate optimizer states. The preceding recovery state is deleted only after publishing its replacement locally. Cleanup is scoped to intermediate V3 states in recorded V3 training runs. Each arm retains its update-36 optimizer and sampler milestones for 30 days. A retry with the same command uses the latest committed optimizer state and existing evaluation rows. Up to six already billed updates and interrupted evaluation requests may repeat. A $12 token-reservation cap includes retries and excludes storage and provider billing adjustments.

The uncached token estimate is **$6.50 total**, with $1.94 for training and $4.57 for scoring after rounding. Plan on roughly **30–60 minutes** for the whole run. The V2.8 sequential arms took 23 minutes combined with lighter evaluation. The V3 estimate allows for checkpoint rollover and 5,760 fixed-path and unrestricted requests across the two cohorts. Queueing, retries and storage can change both time and charges.

Rates for Qwen3.5-4B are $0.737 per million training tokens, $0.33 per million uncached sampling input tokens and $1.005 per million sampled output tokens. The estimate reserves a forward and forward-backward pass for each training prompt and assumes no prefix discount and the full unrestricted output limit. The free storage tier has organization-wide limits of 100 GB and 100 checkpoints. If the organization is already at either limit, the operator must make capacity available or choose paid storage. Paid storage is $0.10 per GB-month across the organization. [Model pricing](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/) · [Storage pricing](https://tinker-docs.thinkingmachines.ai/administration/checkpoint-storage-pricing/)


## Offline verification

The local optics audit regenerated common-draw outcomes, checked the independent draw streams and verified disjoint physical designs between the training and both evaluation cohorts. The V3 smoke check verified the frozen plan, reward ordering, counterbalanced presentations, both JSON digit boundaries, the expected importance-corrected gradient and the installed SDK's signed surrogate mask. Supplementary scoring and checkpoint deletion scope were checked offline. A local fake-provider recovery exercise interrupted an update-12 save, resumed from update 6 and retained only the update-36 optimizer and sampler. Six targeted existing tests and Ruff passed. Remote training, remote checkpoint capacity and V3 model performance remain unverified. The reserved final panel stayed unopened.

The checksummed physical records are in [evidence.json](../../outputs/v30/evidence.json). Per-brief oracle limits, paired simulation tests, dose effects and temperature diagnostics are in [diagnostics.json](../../outputs/v30/diagnostics.json). The frozen method and evidence fingerprints are in [freeze.json](freeze.json), and the token quote and prompt hashes are in [offline-plan.json](../../outputs/v30/offline-plan.json).
