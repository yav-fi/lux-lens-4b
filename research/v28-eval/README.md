# V2.8 full development evaluation

Run from the repository root.

```sh
sh research/v28-eval/run.sh smoke
sh research/v28-eval/run.sh run --execute
```

The paid command evaluates the untouched model and the two retained V2.8 sampler checkpoints on 24 frozen development briefs in both registered orders. It uses up to 24 concurrent requests and prints consolidated results after completion. Raw response and score rows, the quote, and the full report live in a fresh `outputs/v28-full-development/` directory. A partial run leaves its rows there for inspection. The command refuses to overwrite that directory.

Fixed-choice scores the joint continuation probability from the original chat prompt through the closing brace and clean stop for each compact and one-space JSON path. It adds the two disjoint path probabilities per action. Fixed-choice validity means total mass on these 16 exact paths. Fixed-choice optical metrics renormalize that mass. Unrestricted uses eight separate, matched-seed requests per presentation at temperature 1, with a 64-token limit. It accepts any clean response that satisfies the existing JSON contract, including both fixed forms. Invalid completions contribute zero reward and simulated yield, and the full oracle reward as regret. Regret uses the cached yield-mode scalar reward, including near misses.

The report averages over orders within brief and then weights briefs equally. Conditional yield uses the five frozen manufacturing contrasts. Fixed-choice averages per-order feasible-conditional yield. Unrestricted pools feasible responses over both orders within each brief and omits a brief-arm with zero feasible responses for this estimand. Pairwise effects use only jointly defined briefs and report their count. All optical rate contrasts are signed percentage points, and regret contrasts are signed reward points on a 0–100 scale.

Paired differences are reported by brief and by lineage. For outcomes with all six lineages represented, the report includes an exploratory 95% lineage-cluster bootstrap interval and a two-sided cluster sign-flip p-value under a symmetry assumption. With six lineages the minimum two-sided p-value is 0.03125. P-values are unadjusted and descriptive across this reused development panel. On the five contrast briefs across three lineages, show the paired effects and coverage without an inferential claim.

The offline quote assumes no cache discount. Runtime depends on provider queueing and prefix caching. Neither checkpoint is modified.
