# Reserved final evaluation plan

December 5, 2026 · Pending the original sealed inputs and separate spending authorization

## Panel identity and current status

The available workspace contains the original final protocol implementation and metadata for a 14-brief definitive-draw pilot. That pilot has one ancestry and its outcomes were inspected during earlier development. The workspace search found no matching original final seal and independent holdout manifest. The v2 Harbor final directory is a packaging artifact. The V3.1 confirmation panel has already been scored and is a separate cohort. None of these is a substitute for the original reserved panel. Only manifest/index metadata and historical documentation were inspected for this search. No reserved final predictions or outcomes were accessed. [Historical pilot record](../v21-log.md) · [Original sealed scorer](../../lux_frontier/v2/experiment.py)

To activate the plan, supply the original pre-training seal and its matching manifest with the registered task and definitive-draw evidence files. Supply the original registered ranker-training manifest if it differs from the panel manifest. The original seal needs verifiable provenance. The preflight checks its timestamp against the V3.1 execution start recorded on Dec 4 at 11:16:12 p.m. ET, compares the exact registered task IDs and hashes, rejects the known inspected pilot membership, checks definitive draw metadata, and audits the loaded panel against the frozen V3.1 training, calibration, clearance, legacy and confirmation designs. Its output contains counts, hashes, settings and cost, without scores. If the delivered evidence cannot satisfy those checks, the proposal remains blocked. The preflight never creates a replacement seal.

## Registered settings and three-arm compatibility

- **Policies.** Use untouched `Qwen/Qwen3.5-4B`, the selected nominal-only update-32 sampler and the selected manufacturing-aware update-32 sampler. Both samplers have already served the completed V3.1 evaluations. The adapter receipts bind the archived portable files to those exact native sampler paths. Use native Tinker sampler loading while the paths are available and recheck base ID and rank-16 metadata before sampling. The portable PEFT archive records the same selected adapter deltas. A backend change or re-import after the native paths expire requires its own compatibility check and authorization. [Adapter verification](REPRODUCTION.md)
- **Prompts and draws.** Read all inference settings directly from the original seal. Use the original Qwen non-thinking renderer, fixed original candidate order, sealed prompt representation and syntax-example setting, sampling strategy, seed, temperature, top-p, completions per brief, context bound and output limit. Separate sampling uses the original nested seeded per-attempt draws. Use only the original definitive final tolerance labels and retain every brief, including infeasible or no-solution briefs. No follow-up prompt changes, forced prefixes or substitute holdout generation. [Original sampler](../../lux_frontier/v2/rl.py)
- **Scoring.** Use the original strict JSON and nominal acceptance grading. The primary estimator is the mean across briefs of the observed binary `final_pass`, based on nominal feasibility and the sealed per-brief simulated-yield threshold. Count invalid responses as failures. Preserve the original secondary metrics, per-family and per-lineage breakdowns, uniform random, closest-to-spec, physics heuristic, oracle and original registered training-only ranker when applicable. Report the threshold-status sensitivity bounds, including the treatment of unresolved simulation uncertainty. [Original evaluator](../../lux_frontier/v2/evaluation.py)
- **Inference.** Use the original connected ancestry, cohort and group clusters. Report paired 95% cluster bootstrap intervals with 4,000 draws and seed 17. For primary pass-rate contrasts, use the original two-sided cluster sign-flip test, exact through 15 clusters and 19,999 seeded flips with the plus-one correction above that. Keep the original five-hypothesis Holm adjustment. The original runner requires a fourth random-reward arm, which V3.1 lacks. The proposed bridge displays the four available contrasts against Qwen, nominal-only RL, the physics heuristic and closest-to-spec, with the unavailable random-reward slot contributing `p = 1` to the adjustment only. It creates no result for that arm. Approving the new final plan hash approves this disclosed adaptation before any results exist. [Original inference](../../lux_frontier/v2/experiment.py) · [V3.1 bridge](release/final_panel.py)

The final panel is a one-time confirmation of the fixed identities. Final outcomes have no role in training, reward design, checkpoint selection or prompt changes. The final report has its own directory and receipts.

## Quote and timing

Exact panel size, token lengths, request count and cost require the missing original seal. The preflight renders the approved sealed prompts locally and records the exact prompt-token sum and conservative maximum completion cost. It also computes the original application estimate with its 3× margin using the sealed prompt limit. Current published Qwen3.5-4B token rates are $0.33 per million uncached input tokens and $1.005 per million sampled tokens. [Tinker model rates](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/)

For illustration only, the archived V2.1 inference settings specify two separate completions per brief with up to 4,096 input and 32 sampled tokens, temperature 0.6, top-p 1 and seed 38491. Under those settings three arms cost up to **$0.008303 per brief** in uncached tokens, or **$0.024909 per brief** under the original 3× application accounting. A hypothetical 24-brief panel would issue 144 requests, costing up to about **$0.20** in uncached tokens, with a **$0.60** application estimate. A hypothetical 96-brief panel would issue 576 requests and cost up to about **$0.80**, with a **$2.39** application estimate. These are scaling examples rather than assumptions about the sealed panel. At a planning rate of 1–5 seconds per sequential request and 2–5 minutes for initialization and reporting, those sizes imply about **4–17** and **12–53 minutes**, respectively. Provider queueing can extend runtime. The seal's actual settings control the quote. [Archived V2.1 inference settings](../v21-evaluation.json)

## Commands after the original inputs are supplied

Set `FINAL_MANIFEST` and `FINAL_SEAL` to the original files. Set `FINAL_TRAIN_MANIFEST` if the seal registered a distinct ranker input. Omit `--train-manifest` when the panel manifest supplies it. Preflight is local and prints the exact hash and uncached quote.

```sh
env PYTHONPATH=. HF_HUB_OFFLINE=1 HF_HUB_CACHE=.cache/huggingface/hub \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B \
  -m research.v31.release.final_panel prepare \
  --manifest "$FINAL_MANIFEST" --seal "$FINAL_SEAL" \
  --train-manifest "$FINAL_TRAIN_MANIFEST" --output outputs/v31/reserved-final
```

The paid command requires separate user authorization of the hash printed by the preceding command. A completed arm receipt is reused. The inherited runner rejects incomplete arm receipts rather than automatically repeating paid requests.

```sh
env PYTHONPATH=. HF_HUB_OFFLINE=1 HF_HUB_CACHE=.cache/huggingface/hub \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B \
  -m research.v31.release.final_panel execute \
  --manifest "$FINAL_MANIFEST" --seal "$FINAL_SEAL" \
  --train-manifest "$FINAL_TRAIN_MANIFEST" --output outputs/v31/reserved-final \
  --authorization "$APPROVED_FINAL_PLAN_SHA256"
```
