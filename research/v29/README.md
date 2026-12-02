# V2.9 from-scratch matched GRPO

Run from the repository root.

```sh
sh research/v29/run.sh smoke
sh research/v29/run.sh run --execute
```

The two independent arms initialize concurrently from Qwen3.5-4B, with rank 16 and seed 17. The first 36 updates use the original V2.8 prompt construction, candidate order and IDs, batch schedule, sampling seeds, reward functions, and optimizer settings. Preflight reconstructs the V2.8 plan and checks it against both archived plans, including their schedule and source fingerprints. Replay matches the experimental inputs. Provider execution and floating-point reductions can still introduce differences.

Updates 37–108 use four new matched presentation epochs over the frozen roster with fresh candidate IDs and orders. Absolute step numbers keep the GRPO sampling seeds distinct. The runner logs manufacturing gradient strength, maximum constrained action probability, action diversity, and replicated-pair coverage.

The two arms evaluate at 36, 72 and 108 updates on all 24 frozen development briefs in both registered orders. At each milestone the evaluation uses combined compact and spaced joint probabilities and eight separately seeded unrestricted responses per presentation. It reuses the archived untouched rows. The final report includes the original V2.8 36-update results alongside V2.9 at all three doses, including direct paired comparisons between the reproduced and original 36-update arms. It prints all 36 signed pairwise comparisons and lineage-level effects. The full brief-level report is saved to `outputs/v29/consolidated.json`.

The report uses the V2.8 metric definitions and exploratory lineage-cluster intervals and sign-flip tests where six lineages are represented. P-values are unadjusted. The five manufacturing contrast briefs span three lineages and are reported descriptively. Differences across these runs assess replay agreement on the same frozen panel and seed. They do not estimate variation across initialization seeds.

Both arms save a training checkpoint with optimizer state every six updates, plus a sampler checkpoint at 36, 72 and 108. Each new checkpoint has a 30-day TTL. Rerun the same command after interruption to restore the most recent committed state per arm. Recovery can repeat up to six uncommitted updates. Evaluation skips completed result rows. A workspace lock prevents overlapping executions and the journal records repeated attempts. Original V2.8 artifacts and checkpoints are read-only inputs to this workflow.

The projected token cost is $11.22 before cache discounts, storage and retries. This covers $5.81 in training and $5.41 in three matched development evaluations. The estimated wall time is 55–130 minutes with parallel arms and up to 24 concurrent evaluation requests, subject to provider queueing.

## Recover after reaching the free storage limit

The December 1 run stopped after nominal reached 108 and yield-aware checkpointed at 96. Both states and the nominal 108 sampler were confirmed in Tinker's inventory. The 36 and 72 development evaluations each contain all 192 checkpoint-specific result rows. The 108 evaluation has no saved rows.

To authorize cleanup and resume from the repository root, run:

```sh
sh research/v29/run.sh run --execute --prune-recovery
```

Before training, the runner checks that every recorded milestone and the latest optimizer state for each arm still exist. It lists the narrowly scoped deletion candidates and removes them only with `--prune-recovery`. After each replacement optimizer checkpoint is recorded locally, the same flag removes the superseded intermediate checkpoint. Each arm retains its latest optimizer state and all milestone states and samplers. V2.8 and unrelated runs are outside cleanup scope. Milestone TTL remains 30 days. The command then restores yield-aware's Adam state, performs updates 97–108 using the original step indices, reuses nominal's 108 checkpoint, and evaluates the missing 108 rows.

For the paid-storage alternative, switch checkpoint storage to Paid under Billing → Balance in Tinker, then run the same command without `--prune-recovery` to keep all intermediate checkpoints. Tinker bills all stored checkpoint usage on the paid plan at $0.10 per GB-month. [Tinker storage pricing](https://tinker-docs.thinkingmachines.ai/administration/checkpoint-storage-pricing/)
