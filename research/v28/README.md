# V2.8 sampled constrained GRPO

V2.8 trains two independent Qwen3.5-4B LoRA adapters with sampled group-relative policy gradients. It reuses V2.7's frozen 143 training briefs, two seeded presentations with reassigned local IDs, verified single-digit action boundary, and 24 development briefs in two orders. Both arms use rank 16, seed 17, 36 Adam updates at learning rate 2e-5, and gradient norm clipping at 1. All scheduled prompts enter both updates, including groups with zero reward variation. The only difference between arms is the reward contribution from manufacturing yield.

## Reward and gradient

For action (a), let (F) be the set of nominally feasible actions, (y(a)) the frozen training-draw yield and (b(a)) the existing nominal reward. Both arms assign (b(a)=1) on (F) and use the same near-miss reward (at most 0.5) otherwise. The yield arm adds (0.5[y(a)-\operatorname{mean}_{j\in F} y(j)]) for (a\in F). A 25-point yield difference yields a 0.125 reward gap. The bonus averages to zero over feasible actions with equal weights. Every feasible action still beats every infeasible action. Identical policy probability on feasible actions is neither assumed nor enforced. Once a policy prefers particular feasible actions, its probability-weighted bonus can also affect the incentive to enter that set. The development endpoint conditions on feasibility to measure choice within the set.

Append the JSON prefix through the colon to the frozen prompt. A single Tinker pass scores the eight next-token IDs. Let (\pi_\theta) be softmax of the eight log probabilities divided by 2. The learning and evaluation policy is this constrained categorical distribution. Locally sample 64 independent actions with replacement from the behavior distribution (\mu=0.6\pi_{\rm old}+0.4U_8), using identical per-prompt random streams in both arms. The server computes the prompt once per forward pass, regardless of group size. The prompt and colon prefix condition the model. Only the selected digit receives reward credit.

For sampled reward (r_i), use (A_i=r_i-\operatorname{mean}_{j\ne i}r_j). This is the usual mean-centered GRPO advantage times (64/63), with no per-group standard-deviation scaling. Scaling by noisy group variance would change the relative strength of our reward terms and remove the unbiasedness argument below. Minimize the single-update importance-weighted surrogate

```text
loss = -mean_i [ A_i * pi_theta(a_i) / stop_gradient(mu(a_i)) ]
       + 0.025 * KL(U_8 || pi_theta)
```

The action draw and cached reward are fixed during differentiation. Each leave-one-out baseline is independent of its draw, conditional on the prompt and behavior policy. The expectation of the reward gradient is therefore the gradient of negative expected reward under (\pi_\theta). The denominator uses the actual tempered, mixed sampler probabilities. The uniform exploration floor bounds the likelihood ratio at the rollout parameters by (1/0.6). Each group is used once at that same parameter snapshot, so stale-policy ratio clipping serves no purpose here. The loss uses one selected action token per draw and requires neither sequence ratios nor a full-vocabulary sampler. Tinker differentiates the custom loss with respect to its eight log probabilities and sends the signed derivative back in a linear cross-entropy surrogate. The surrogate's weights are policy gradients. [Tinker custom losses](https://tinker-docs.thinkingmachines.ai/tinker/losses/custom/)

## Exploration and controls

Every behavior action has at least 5% probability. Even under extreme policy saturation, any designated pair appears together with at least 92.61% probability per 64-draw group, calculated by inclusion-exclusion. The 56 all-feasible replicated-contrast briefs contribute 112 presentations where nominal rewards tie and the manufacturing reward has at least a 0.125 gap. Mixed-feasibility groups remain in the same schedule.

Pair coverage alone cannot provide a large policy gradient if the target policy gives one action almost all its probability. Fixed temperature 2 softens the policy, and forward KL from uniform provides a restoring logit gradient proportional to (\pi-U_8) even in saturation. A plain entropy bonus, equivalent up to constants to KL in the reverse direction, has a vanishing gradient in that limit. The KL coefficient is shared and fixed. The comparison reports actual pair coverage and manufacturing and KL logit gradient magnitudes by epoch and brief category. No claim about sustained training signal is made before this readout. The KL penalty is a regularizer, with no extra reference-model calls.

V2.6's random reward gave identical actions independently varying rewards and used a manufacturing-sensitive optical-span gate. Its old checkpoint has different action semantics, admission and update dose. It serves as historical evidence. A new random-reward arm would measure sensitivity to reward noise, while the matched nominal arm directly isolates the manufacturing reward contribution. The full run therefore has two paid arms. The archived untouched base is reused by verifying prompt and task fingerprints and rescaling the same eight raw digit log probabilities to temperature 2.

## Readout

The primary outcome is the final 36-update yield-minus-nominal difference in expected simulated yield conditional on selecting a feasible action. It uses the five pre-existing replicated development contrasts at temperature 2 and weights the two orders and the five briefs equally. Report paired effects by brief and lineage. Advance to independent confirmation if the primary difference is positive, at least two lineages have positive mean effects, and all-panel expected yield is at least as high as the nominal arm's. The full development panel also reports nominal feasibility, simulated yield, threshold pass probability, yield regret and raw allowed-digit mass. A temperature-1 view measures sensitivity to the decision temperature. This is a single-seed development screen under simulated tolerances and constrained selection. Independent confirmation is needed for a generalization claim.

## Verification and execution

Run the offline checks from the repository root.

```sh
sh research/v28/run.sh plan
sh research/v28/run.sh smoke
```

The smoke test exhausts the joint behavior distribution for a two-draw group and verifies that the expected importance-corrected gradient equals the exact expected-reward gradient with KL. It checks reward invariants over the full roster, invokes the installed SDK's local custom-loss conversion with a real datum, and checks specifically that only the digit row receives signed surrogate weights. In a deliberately collapsed prompt, the sampled group covered eight actions and had a manufacturing reward span of 0.28125. The direct reward gradient was nearly zero and the KL gradient opposed saturation. The smoke also reconstructs all 48 archived base presentations. Remote Tinker execution and Qwen transfer are pending.

After explicit authorization for both arms:

```sh
set -e
sh research/v28/run.sh run --arm nominal --execute
sh research/v28/run.sh run --arm yield --execute
sh research/v28/run.sh report
```

The quote is 767,902 forward-only and 657,378 forward/backward input tokens per arm, including final evaluation. At $0.737 per million for both operations, estimated token charges are **$2.10 total**. The combined application estimate is **$6.50** with a 3× margin and $0.10 storage allowance per arm. The script rejects a quote over **$3.50 per arm**. These are application estimates and checks. Provider billing reflects actual usage. Sequential runtime is a planning estimate of **10–45 minutes for both arms**, assuming roughly 5–30 seconds per update and allowing for initialization, evaluation and checkpointing. Provider contention can extend it. [Tinker pricing](https://thinkingmachines.ai/tinker/pricing/)

Outputs live under `outputs/v28/<arm>/`. The ledger reserves tokens before calls and records sampled actions, behavior probabilities, diagnostics, confirmed optimizer steps, a seven-day sampler checkpoint and evaluation rows. A partial arm retains its records in place and refuses overwrite. The final report requires both arms to finish with the same plan and update count.
