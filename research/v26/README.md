# V2.6 expanded manufacturing-contrast experiment

## V2.5 evidence

The frozen development panel contains 24 briefs from six optical lineages. Five briefs from three of those lineages have an ordered nominally feasible pair with at least a 25-point simulated yield gap in two disjoint draw streams. Each of the five includes a pair that straddles 62.5% in both streams.

| V2.5 policy | Nominal probability, all briefs | Expected yield, all briefs | Conditional yield, five contrasts, fixed choice | Conditional yield, five contrasts, unrestricted |
| --- | ---: | ---: | ---: | ---: |
| Untouched | 82.13% | 44.11% | 68.54% | 69.82% |
| Yield-aware | 88.85% | 47.97% | 68.75% | 68.75% |
| Nominal-only | 91.06% | 49.15% | 69.17% | 69.41% |
| Random reward | 47.58% | 20.93% | 58.31% | 51.04% |

The fixed-choice contrast column weights briefs and orders equally. The unrestricted contrast column pools nominally feasible responses. Of the 3.86 and 5.04 points of fixed-choice yield gain for the two optical arms, only 0.44 and 0.56 came from selecting among already-feasible starters. In the five contrast briefs those contributions were 0.08 and 0.56 points. The contrast results are descriptive.

V2.5 realized 27 yield-aware, 21 nominal-only and 40 random-reward updates. The first and last 80 groups in each optical arm moved from 21 to 68 groups containing at most one distinct valid starter. At the same time, the yield-aware gate-eligible rate fell from 30/80 to 4/80. Nominal eligibility among non-pure briefs fell from 18/74 to 1/75. The yield-aware arm saw both sides of a replicated contrast in 12 of 123 attempts. [Analysis](../../outputs/v25/matched40/manufacturing-analysis.json)

## Optical expansion

Preserve all 73 legacy qualified training briefs, including their 28 replicated contrasts. Generate new pools from first-order element powers, separate spherical surface bends, center thicknesses, stops and calibrated image planes. The new train-only forms are crown-first and flint-first doublets, plus front-negative and rear-negative triplets. Each brief has eight new physical prescriptions, a separate field, focal length and aperture target, and a fixed or axially adjustable manufacturing process from the original protocol. The candidate pools include competing designs with different rim-clearance margins. The nominal optical specifications are based on clean ray traces with explicit MTF floors before any manufacturing builds are drawn.

Use the frozen 25-trial optimizer, 128 pupil samples with 256 near the MTF threshold, the original two reward functions and the 62.5% simulated yield threshold. A new brief counts once per physical pool. A qualified pair must be nominally feasible, tie on nominal reward, and keep the same direction and at least a 25-point simulated yield gap while straddling 62.5% on both the eight construction and 16 training draws. Use common draws across candidates and disjoint seeds across phases. Recheck nominal feasibility of all eight refined prescriptions at 256 and exclude any unstable new brief. Reference forms also undergo independent paraxial and Snell-law ray checks. These are clean and perturbed simulations of synthetic optical designs, so the results establish repeatability in the modeled tolerances. The engineered clearance advantage may be easier to learn than smaller robustness differences in other designs.

The expansion registry records source manifests, task checksums, qualification outcomes and rejections. The development panel remains frozen. The reserved final panel is outside generation, validation and training inputs. [Expansion registry](../../outputs/v26/expanded/expanded-data.json)

Offline qualification retained 70 new briefs and 560 new starter prescriptions. Contrast coverage grew from 28 to 98 briefs, and all-eight-nominal contrasts grew from 5 to 56. The largest nominal MTF change on the retained refined prescriptions at 256 samples was 0.00119, with no feasibility flips. The median strongest yield gap replicated on both streams was 62.5 percentage points across the new briefs. All 70 new briefs appear by round 36, the earliest possible 36-update checkpoint. The schedule covers 140 distinct briefs. The other three legacy briefs stay in the roster without a slot because they have neither nominal variation nor a qualifying contrast.

The archived generation batches used seed 17291 and design indices 0–87 and 88–111. The first batch cycled through 1°, 2°, and 3°. Requests for an unconfigured 2° field were rejected. The supplemental batch used only the configured 1° and 3° fields. The source manifests preserve those rejections and the actual prescriptions and traces.

## Operating plan

- Start three independent Qwen3.5-4B Tinker adapters from the base model, with thinking disabled. Keep the strict single-starter JSON contract, rank 16, learning rate 0.00002, candidate shuffling, four-group admission capacity, and 0.10 minimum valid optical reward span. The yield-aware, nominal-only and random-reward arms share seeds, attempted briefs, permutations and sampling temperatures.
- Target **36 actual optimizer updates**. Allow up to 60 matched rounds to find the informative groups, with eight complete briefs per round. Use two all-eight-nominal contrasts, three contrasts with nominal failures and three other mixed-feasibility briefs per round. The six briefs with nominal variation preserve signal for the nominal arm. The schedule prioritizes less-seen physical designs and lineages in early admission positions.
- Draw 12 samples per group, up from eight in V2.5. In each 20-round block, alternate cooler and warmer temperatures per group within a round. Temperatures advance from 1.40/1.65 to 1.50/1.70 and then 1.55/1.75. This preserves a cooler sampling lane while escalating exploration as run history grows. Compare each temperature's validity, distinct selections and gate eligibility separately. The control uses the same temperatures and seeds. The preflight projects gradient coverage over a range of informative-group rates and gives no credit to an unmeasured temperature effect.
- Save 30-day checkpoints both every 12 rounds and exactly at 30 and 36 actual updates. Once an arm reaches 36, keep its common rollouts and stop its optimizer. The full development comparison uses the shared 36-update checkpoints if all arms reach 36. Otherwise it uses the shared 30-update checkpoints if all reach 30. If one falls short of 30, the evaluation commands refuse before making calls and the training-only report records the shortfall. Matching updates leaves possible differences in gradient example counts and coverage, which the report exposes.
- Intermediate evaluations read six fixed sentinel briefs in both orders, at a constant temperature, separately from final evaluation. The full comparison matches the archived untouched baseline, two registered orders and both canonical JSON forms for fixed choice, and temperature 1.25 with eight completions per order for unrestricted evaluation. Primary outcome is expected simulated yield conditioned on nominal feasibility on the five replicated development contrasts, with both orders equally weighted. Report nominal selection, binary success, conditional regret and unrestricted confirmation alongside it.

With 15% independently eligible groups in the simulation of the frozen schedule, yield-aware, nominal-only and random reward average 36.0, 35.1 and 36.0 updates with 50, 40 and 51 distinct gradient briefs. About 21, 9 and 21 of those are from the expansion. At 10% eligibility, the nominal-only arm averages 28 updates. This sensitivity calculation assumes a steady eligibility rate and excludes all-eight-nominal groups from nominal-only gradients. Actual Qwen eligibility and coverage are unmeasured.

## Learning-signal readout

Run `sh research/v26/run.sh signal` during training, or append `yield`, `nominal`, or `random` for one arm. The command reads local journals and prints JSON. Each arm has totals, individual temperature, curriculum-category and 12-round checkpoint-interval breakdowns, and their observed intersections. A null dimension denotes a subtotal. Use `sh research/v26/run.sh signal yield | jq '.yield.total'` for a compact view.

The readout counts groups that sampled both valid members of a replicated nominally feasible pair with a gap of at least 25 simulated yield points in both draw streams. It counts how many went into confirmed updates with nonzero advantages and how many put a nonzero advantage on a member of the pair itself. For all-eight-nominal briefs it also counts distinct physical pools and distinct scale-preserving starter prescriptions receiving a nonzero advantage on a replicated pair. Repeated completions and profile variants do not inflate the distinct-design count.

Exposure shares use confirmed nonzero groups as their denominator. Manufacturing exposure requires a nonzero-advantage pair member and both sampled choices. Nominal-feasibility exposure requires valid nominal passes and failures in the group. The readout counts manufacturing-only, feasibility-only, both and neither, and distinguishes optical reward contrasts from exposure in the random-reward control. These counts describe the examples used in updates. They do not measure gradient norms or apportion learning causally. Completed groups appear once journaled and published by the ledger. Examples count toward updates after ledger confirmation. On resume, superseded rounds leave the retained history. The final manufacturing analysis uses each arm's history through its selected shared optimizer checkpoint, including the update saved at that checkpoint.

## Commands

Run from the repository root. The paid commands are for the operator. They require `--execute`. The training command reserves a distinct output per arm and verifies local budget before starting or resuming. A failed evaluation reserves its path for review. The hard application cap includes all three arms plus their evaluations and is separate from provider billing.

The conservative offline quote is $106.34, including three training estimates of $32.096 and three evaluations in each evaluation mode. The combined application cap is $118.074, including the $36 cap per training arm. No paid execution was used for this preflight. [Frozen plan](../../outputs/v26/expanded/plan.json)

```sh
sh research/v26/run.sh monitor
sh research/v26/run.sh intermediate
sh research/v26/run.sh signal

(
  set -e
  for arm in yield nominal random; do
    sh research/v26/run.sh train "$arm" --execute
  done
)
```

Resume only the interrupted arm using its verified checkpoint.

```sh
sh research/v26/run.sh train yield --resume --execute
```

After training, write the training-only report, then run the shared-dose comparison if all arms reached a preregistered milestone.

```sh
sh research/v26/run.sh report --training-only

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

Outputs go under `outputs/v26/expanded/`. The earlier 24-round V2.6 plan and V2.5 execution records remain at their original paths. Their frozen source hashes correspond to their original revision.
