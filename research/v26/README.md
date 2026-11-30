# V2.6 manufacturing-contrast experiment

## V2.5 offline readout

The 24 frozen development briefs span six optical lineages. Fixed-choice results weight both registered orders and use probabilities normalized across the eight starter IDs and two canonical JSON forms. Unrestricted results use eight completions per order. Five briefs across three lineages contain a nominally feasible pair with a simulated yield gap of at least 25 percentage points in both the construction and development draw streams, in the same direction. Each of the five includes a pair that straddles the 62.5% threshold in both streams. This slice contains ten fixed-choice prompt instances and 80 unrestricted responses per policy.

| V2.5 policy | Nominal probability, all briefs | Expected simulated yield, all briefs | Conditional yield, contrast briefs, fixed choice | Conditional yield, contrast briefs, unrestricted |
| --- | ---: | ---: | ---: | ---: |
| Untouched | 82.13% | 44.11% | 68.54% | 69.82% |
| Yield-aware | 88.85% | 47.97% | 68.75% | 68.75% |
| Nominal-only | 91.06% | 49.15% | 69.17% | 69.41% |
| Random reward | 47.58% | 20.93% | 58.31% | 51.04% |

The fixed-choice contrast column averages conditional yield equally by brief and order. The sampled contrast column pools valid nominally feasible selections. For attribution, write expected yield at each brief/order as nominal probability times conditional yield and split the change symmetrically between these two factors. On all briefs, the yield-aware arm gained 3.86 points of expected yield, with 3.42 from nominal feasibility and 0.44 from selection among nominally feasible candidates. The nominal-only arm gained 5.04 points, with 4.48 from feasibility and 0.56 from conditional selection. On the five contrast briefs the conditional-selection components were +0.08 and +0.56 points. These are descriptive simulated outcomes from a small slice.

The yield-aware, nominal-only and random arms attempted 320 groups each and recorded 27, 21 and 40 optimizer updates, respectively. Accepted groups fell from 27 to 4 and from 18 to 1 between the first and last 80 attempts in the optical arms. Groups with at most one distinct valid selection rose from 21 to 68 in both. Of 123 scheduled contrast groups per arm, 12, 11 and 21 sampled both sides of a replicated pair, and 12, 3 and 18 contributed updates. The underlying results and contrast pairs are in `outputs/v25/matched40/manufacturing-analysis.json`.

## Frozen V2.6 design

- Start three independent Tinker adapters from Qwen3.5-4B with thinking disabled. Keep V2.4 rewards, optical grading, 62.5% simulated yield threshold, rank 16, learning rate 0.00002, candidate shuffling, and capacity for four admitted groups per optimizer update. Retain the strict single-starter JSON contract and 0.10 minimum valid optical reward span.
- Schedule 24 rounds of eight complete eight-candidate briefs. Draw 12 completions per group at temperature 1.50, up from eight at 1.25. Match task order, candidate permutations, sampling and seeds across arms. The extra samples and higher temperature are intended to counter the late loss of distinct selections. Report invalid responses, reward eligibility before applying the update cap, and accepted groups separately.
- In each round use one contrast brief with eight nominally feasible candidates, four replicated contrast briefs that also contain nominal failures, and three briefs with mixed nominal feasibility. This increases contrast exposure from 123/320 to 120/192 groups and from 984 to 1,440 attempted contrast completions per arm. The schedule attempts 70 distinct briefs from three train-only lineages, with 58 distinct briefs in the first four positions of at least one round.
- The 28 contrast briefs cover 22 physical groups and three ancestries. The same ordered pair must have a gap of at least 25 simulated yield points on eight construction draws and 16 disjoint training draws. Use paired draws within each phase. Offline replay verified 110 such pairs, 69 of which straddle the threshold in both phases. The qualifying pairs tie under nominal reward, and their yield reward gap clears the admission gate. These yield estimates come from simulation.
- Cap each arm at 12 verified optimizer updates and finish the entire common rollout schedule. Report the actual update count, contributing completions, distinct gradient briefs and accepted groups containing both sides of a replicated contrast. Treat comparisons as update-confounded if an arm misses 12. Equal update counts can still have different gradient data and distributions. Use one seed per arm for this development experiment.
- Save training state and sampler weights after rounds 6, 12, 18 and 24 with a 30-day TTL. Intermediate readouts use six fixed development briefs across both orders at the training temperature. Use only the round-24 checkpoint for the full comparison. Match the archived untouched baseline using both JSON forms and both orders for fixed choice, and temperature 1.25 and eight unrestricted responses per order. The reserved final panel is outside the experiment inputs.

The primary comparison is yield-aware versus nominal-only expected simulated yield conditioned on selecting a nominally feasible starter on the five replicated development contrasts, equally weighted by brief and order. Check the direction against untouched and random reward, and corroborate with unrestricted conditional yield, regret against the best nominal starter, and the two orders. Report overall nominal feasibility and binary pass alongside these results. A gain concentrated in feasibility or a single contrast brief remains weak evidence of manufacturing-specific learning.

## Execution from the repository root

The frozen offline quote is $56.51 with $82.074 in combined application caps. Training quotes at $15.486 per arm, fixed choice at $1.757 per arm, and unrestricted at $1.594 per arm. Local caps include storage and any explicit, budget-checked training resume. A failed evaluation reserves its output path for review. Application accounting is separate from provider billing.

```sh
# Offline commands. Run preflight only if the frozen plan is absent.
sh research/v26/run.sh preflight
sh research/v26/run.sh analyze v25
sh research/v26/run.sh monitor
sh research/v26/run.sh intermediate
```

```sh
(
  set -e
  for arm in yield nominal random; do
    sh research/v26/run.sh train "$arm" --execute
  done
)

# For an interrupted arm with a recoverable intermediate checkpoint
sh research/v26/run.sh train yield --resume --execute
```

```sh
(
  set -e
  for arm in yield nominal random; do
    sh research/v26/run.sh fixed "$arm" --execute
    sh research/v26/run.sh sampled "$arm" --execute
  done
  sh research/v26/run.sh report
  sh research/v26/run.sh analyze v26
)
```

Outputs go under `outputs/v26/contrast/`. The frozen V2.5 execution plan uses the source hashes from its original revision. Use that revision for a V2.5 rerun.
