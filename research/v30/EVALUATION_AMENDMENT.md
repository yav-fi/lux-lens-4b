# V3.0 evaluation protocol amendment

Dated December 2, 2026, before viewing V3.0 model results. This amendment adds descriptive evaluation outputs. The registered supplemental primary comparison, sign-flip test, transfer criterion, model checkpoints, training schedule and sampled GRPO objective remain as specified in the original protocol. [Original protocol](PROTOCOL.md)

## Forced JSON prefixes

Save all continuation-token log probabilities from each of the 16 existing fixed-path requests in `token_logps`. Each inner array aligns with the corresponding `fixed_tails` array in the plan. The order is compact IDs 1–8, then spaced IDs 1–8. The sum still produces the registered complete-path probability through the closing brace and clean stop.

For each prefix, extract the log probability at the candidate digit, immediately before the closing brace and stop. Normalize across the eight digits at temperature 1. Also report the arithmetic mean of the two normalized distributions, giving each forced prefix equal weight. Report the candidate probabilities per arm, brief and order. Score nominal feasibility, expected yield over the eight actions, and expected yield conditional on feasibility. This probe removes the model's propensity to emit the prefix or terminate the response from the selection metric. The two prefix contexts can still induce different digit policies.

The archived untouched legacy rows contain complete-path sums and lack the token-level values needed for this probe. Legacy forced-digit comparisons involving untouched Qwen are unavailable. Reuse its archived fixed-choice and unrestricted rows in the registered and fresh-stream reports. The supplemental untouched model receives the original fixed-path probes and supports all forced-digit comparisons. No extra inference requests are scheduled.

## Tolerance streams and sensitivity

Keep the original legacy development report and rescore the same fixed-choice probabilities and unrestricted selections against the frozen 32-build development audit. Show both historical and fresh views with per-brief signed differences. Keep the five manufacturing contrasts selected using the historical records and retain their original per-brief order aggregation. Fresh draws test sensitivity to the manufacturing labels on the same development prompts. They carry more weight when judging robustness to the tolerance draws. Show sign disagreements across streams explicitly in interpretation.

For the historical legacy, fresh legacy and supplemental views, report signed yield-aware minus nominal, nominal minus untouched, and yield-aware minus untouched effects. For expected yield and feasible-conditional yield, retain the original estimates and report eligible counts, jointly estimable brief IDs and leave-one-lineage-out estimates. Recalculate each estimate with the corresponding weighting, using equal brief weights on legacy development and equal lineage weights on the supplement. The leave-one-lineage-out values are descriptive and do not change the registered decision rule.

Report unconditional simulated yield alongside feasible-conditional yield. In unrestricted generation, invalid and infeasible outputs contribute zero. For fixed choice, report the simulated yield contributed by the enumerated paths without renormalizing their total mass. This quantity counts the remaining mass as zero. Unrestricted generation estimates yield across all valid JSON forms. The forced-digit diagnostics condition on an externally supplied prefix and one of the eight legal digits.

## Freeze record

The repository freeze records the original method digest, the amended method digest and the amendment date. The evidence-content digest and all original plan values outside the source fingerprints remain identical. The original and amended offline plans provide a record of the change. [Freeze record](freeze.json)
