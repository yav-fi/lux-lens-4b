# V2.7 matched optical selection experiment

## What V2.6 established

Each prompt describes a camera brief, eight independent starter prescriptions, their initial optical measurements, the refinement bounds and a manufacturing profile. A frozen 25-trial optimizer refines each starter. Nominal feasibility tests the refined lens against the clean physical and optical requirements. Simulated yield counts passing perturbed builds under the specified process. Nominal failures receive a graded near-miss reward. The yield reward assigns feasible designs 0.05 + 0.95 times their yield fraction and scales the near-miss reward by 0.04. The nominal reward gives every feasible design 1. Construction and scoring use disjoint draws. These outcomes concern synthetic optics under the modeled process.

The 480 attempted groups per arm used twelve separate samples each. Round-60 checkpoint metadata confirms 19, 19 and 36 updates for yield, nominal and random. Accounted training-token estimates total $51.55. The two optical arms fell below the registered 30-update fallback. Their 19-update development comparison is exploratory.

| Evidence from journals | Yield-aware | Nominal-only |
| --- | ---: | ---: |
| Groups with at most one valid action, first / last 96 | 23 / 92 | 24 / 75 |
| Accepted groups, first / last 96 | 45 / 1 | 20 / 1 |
| Constant valid training reward, all 480 | 409 | 452 |
| Other rejections, small optical span / capacity | 12 / 6 | 0 / 0 |
| Groups with a nonzero advantage / gradient examples | 53 / 552 | 28 / 281 |
| Feasible replicated pair sampled with active pair member | 25 | 5 |

The yield arm got genuine manufacturing exposure. Thirteen distinct all-feasible physical pools supplied active replicated pairs. Only 27 of all 480 groups sampled a replicated pair at all. The nominal arm gave equal reward to feasible pair members even when both appeared alongside a failure. Every one of its 28 gradient groups contained a feasibility contrast. The random arm assigned independent completion rewards, allowing identical actions to receive different rewards. It still passed a shared optical-span gate and stopped optimizing at 36 updates. Its 131 admissions measure a different source of variation.

The training loop mean-centers valid sampled rewards, masks malformed responses, then applies the same advantage to every response token including punctuation and termination. A repeated action yields exactly zero gradient within its group. Raising temperature and adding diverse physical pools did not restore within-prompt exploration. All eight IDs still appeared in the last 96 groups of both arms. The later, hotter phases are confounded with further training. The journals identify gradient starvation and a secondary gate loss. They cannot isolate the causal effect of learning rate, temperature, token credit assignment or any single optimizer update.

The original gate also checked the **yield-mode** span for every arm, including nominal and random. This made exposure in the nominal control partly conditional on manufacturing labels. Moreover the original rewards changed both the relative weighting of failures and the ranking among feasible designs. These facts motivate the narrower intervention below.

| Two-form conditional evaluation | Base | Yield-aware | Nominal-only |
| --- | ---: | ---: | ---: |
| Nominal choice probability, all 24 | 82.13% | 91.67% | 91.62% |
| Expected simulated yield, all 24 | 44.11% | 49.74% | 49.76% |
| Expected yield conditioned on feasible action, five contrast briefs | 68.54% | 71.8750% | 71.8750% |
| Gain from feasible mass, percentage points | | 4.69 | 4.66 |
| Gain from choice among feasible designs, percentage points | | 0.94 | 0.99 |

The decomposition applies the symmetric product difference to feasible mass times conditional yield within each brief and presentation, then averages. In the five-brief row each order and brief has equal weight. Both arms learned a better feasibility policy under this probe. The manufacturing advantage at matched updates is indistinguishable at the displayed precision.

**Serialization.** The two-form evaluator scores full compact and two-space-indented JSON including the stop token. In the final 96 training groups, all 1,129 valid yield-arm responses and 1,042 of 1,119 valid nominal-arm responses used single-line JSON with one space after the colon. The other 77 valid nominal responses were compact. Both arms returned that spaced form with a clean stop on all 12 final development sentinel presentations. In the compact likelihood records the median best digit log probability after the colon was -19.38 for yield and -5.44 for nominal. Earlier compact-prefix tokens and the best closing and stop probabilities were near log probability zero. This localizes the compact mass loss to the point where a space can precede the digit. The journal counts and teacher-forced probabilities have different temperatures and prompt coverage. They establish a strong serialization explanation while leaving the unrestricted distribution across all 24 briefs unmeasured.

## Matched intervention

Use the same frozen 143 training briefs. Each epoch includes every brief once with independently shuffled candidate order and reassigned local IDs. The two arms share both epochs, labels, batches, rank-16 initialization seed, Adam settings and learning rate. No stochastic admission, pair selection or rollout enters the update. Nominal-only supervision uses only nominal outcomes on this common manufacturing-enriched roster.

For each brief, the nominal target distribution is softmax(4 × nominal reward). Let M be its total probability on feasible actions. Keep each infeasible target probability identical in both arms. Among feasible actions the nominal arm distributes M uniformly. The yield arm distributes M in proportion to exp(4 × training yield fraction). A 25-point yield difference gives odds of e to one within that set. This is a deliberate new reward formulation. A single score temperature commits to graded preferences without turning sixteen simulated builds into a hard winner label.

Append the compact JSON prefix through the colon to the verified Qwen chat prompt. Give the final prompt position eight next-token targets in one Tinker cross-entropy datum. Every other position has zero weight. Standard full-vocabulary cross-entropy also encourages probability on the legal digits. The controlled decision rule renormalizes those digit probabilities and the application can serialize the chosen ID. A previously unlikely action has logit gradient p minus q, so it receives corrective signal even when finite rollouts would never encounter it. A direct expected-reward gradient would still multiply by current action probability. The eight-target loss is documented and supported by the pinned SDK. [Tinker cross-entropy](https://tinker-docs.thinkingmachines.ai/tinker/losses/cross-entropy/)

## Decision and budget fixed before execution

Compare the two final 36-update policies. Primary is yield minus nominal expected simulated yield conditional on feasibility on the five existing replicated development contrasts. Average the two registered orders within brief and weight briefs equally. Report each paired brief difference with its lineage. Secondary outcomes cover all 24 briefs and include feasible probability, simulated yield, threshold pass probability, yield-fraction regret and raw legal-digit mass after the forced prefix. V2.6 oracle regret used the scalar reward and has a different scale.

Advance to independent confirmation only for a positive primary difference, positive mean difference in at least two of the three contrast lineages, and no decrease in all-panel expected yield relative to nominal. A null result ends this pilot. Five related contrasts, one initialization and repeated use of development data support a screening decision only. A claim of generalization requires a separately authorized frozen-panel comparison. Free-generation format and termination are outside this constrained decision endpoint.

Reuse the untouched model's archived per-digit log probabilities at the identical compact prefix, checking prompt and task hashes. Prior GRPO checkpoints serve as historical evidence. Both new adapters start from the same base because the action interface, objective, supervision and training dose changed. The reserved final split is excluded.

Run from the repository root. Offline commands:

```sh
sh research/v27/run.sh audit
sh research/v27/run.sh smoke
sh research/v27/run.sh plan
```

The smoke test uses real rendered and relabeled prompts, constructs SDK datums, checks masks and the analytical gradient under a collapsed policy, fits two local eight-logit policies on one real contrast, checks matched class mass throughout the roster and reconstructs the base evaluation. It tests the training mechanism locally. Remote execution and transfer to held-out optics remain open.

After explicit paid authorization:

```sh
set -e
sh research/v27/run.sh run --arm nominal --execute
sh research/v27/run.sh run --arm yield --execute
sh research/v27/run.sh report
```

Per arm, 286 training presentations consume 657,378 input tokens. The 48 final evaluation presentations consume 110,524 forward-only tokens. At $0.737 per million for both training-client operations, the token estimate is $0.566 per arm or $1.132 total. The application quote with a 3× margin and $0.10 storage allowance per arm is $3.596 combined. Each arm refuses a quote above $2. The estimate assumes the quoted token rates, one successful execution and one seven-day sampler checkpoint per arm. It is an application estimate, not a provider billing limit. [Tinker rates](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/) and [billing terms](https://thinkingmachines.ai/tinker/pricing/)

Outputs under `outputs/v27/{nominal,yield}/` contain a plan fingerprint, token reservations, acknowledged steps, checkpoint URI and per-order eight-action log probabilities. A partial run keeps its directory and cannot silently restart or overwrite an arm. Reconcile its ledger and provider charges before authorizing recovery.
