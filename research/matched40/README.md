# Lux Lens 40-step matched experiment

Run from the repository root with the existing .venv, local frozen V2.3/V2.4 outputs, and cached Qwen tokenizer. Offline preflight is already frozen in outputs/v25/matched40/plan.json. The commands use the same tracked source and data fingerprints. The preflight command creates that file once on a fresh workspace with the same inputs.

```bash
rtk proxy sh research/matched40/train.sh preflight  # only on a fresh workspace
rtk proxy sh research/matched40/train.sh monitor
```

## Training

Run these in separate terminals for concurrency, or run each after the previous one completes. Each fresh command creates a separate adapter from Qwen3.5-4B, using the common seed and schedule. The nominal arm uses the existing nominal reward, which grants 1 for a nominal pass and uses the existing near-miss value otherwise. The common admission gate and random-reward control carry forward from V2.4.

```bash
rtk proxy sh research/matched40/train.sh train yield --execute
rtk proxy sh research/matched40/train.sh train nominal --execute
rtk proxy sh research/matched40/train.sh train random --execute
```

There are 40 scheduled steps, eight groups of eight sampled per step and at most four admitted groups per update. The 73 qualified briefs span Cooke, short-flint and rear-fluorite. Each lineage's queue cycles through its eligible briefs before reuse, and the allocator favors giving more distinct briefs an early chance at admission. Report actual distinct gradient-contributing briefs by lineage. The 30-day sampler and optimizer checkpoints are scheduled for steps 10, 20, 30 and 40. The application estimate includes the repository's checkpoint storage reserve. Confirm available Tinker storage before running all three arms.

Monitor at any time. A training command requires an explicit flag. Per-arm locks prevent simultaneous starts and each invocation keeps a distinct attempt ledger. A fresh start cannot overwrite or replace an existing attempt. To resume a stopped arm, use the same arm name with both flags. The launcher verifies the remaining cumulative spending and completion limits before loading the saved optimizer state. If interrupted between checkpoints, it replays the unfinished interval with the same schedule and charges the previous attempt to the arm. An interruption before the first checkpoint has no recoverable optimizer state. Stop for manual review if the latest attempt has no ledger, the checkpoint has expired, or the resume quote exceeds the cap. A completed step-40 checkpoint is the endpoint.

```bash
rtk proxy sh research/matched40/train.sh monitor
rtk proxy sh research/matched40/train.sh train yield --resume --execute
```

## Development evaluation and report

Training automatically samples the same six frozen sentinel briefs, one per lineage, in both orders at step 0 and after steps 10, 20, 30 and 40. Intermediate readout is offline and reuses these records. The full fixed-choice evaluation scores eight choices in both JSON forms on 24 briefs in both orders at step 40, with existing untouched Qwen probabilities reused. Full unrestricted evaluation uses eight independent replies per brief/order for each policy, including a fresh untouched baseline, with the same V2.3 evaluation decoder.

```bash
rtk proxy sh research/matched40/evaluate.sh intermediate
rtk proxy sh research/matched40/evaluate.sh intermediate nominal

set -e
for arm in yield nominal random; do
  rtk proxy sh research/matched40/evaluate.sh fixed "$arm" --execute
done
for policy in untouched yield nominal random; do
  rtk proxy sh research/matched40/evaluate.sh sampled "$policy" --execute
done
rtk proxy sh research/matched40/evaluate.sh report
rtk proxy jq '{cost, training, fixed_choice: .fixed_choice.overall}' outputs/v25/matched40/report.json
```

An evaluation reserves its named output before API calls. A failed run leaves that reservation and raw records for review. The scripts have no automatic rerun path for a failed evaluation. The consolidated report verifies matching attempted tasks, seeds, orders and hashes across retained training segments. It includes checkpoint diagnostics, gradient coverage, conditional fixed-choice and argmax outcomes, unrestricted outcomes, lineage and order slices, engineering comparators, and application accounting. The reserved final benchmark is outside this experiment.

## Budget and time

| Component | Budget estimate |
| --- | ---: |
| Three arms, including intermediate evaluations and checkpoint reserve | $68.919207 |
| Three full fixed-choice checkpoint evaluations | $5.27159232 |
| Four full unrestricted evaluations | $6.376736 |
| Total before interruptions | $80.56753532 |
| Total configured cap, including explicit resume headroom | $110.674 |

The V2.4 training ledgers recorded about 1,189 seconds for six steps and V2.3 about 1,351 seconds. Forty steps project to about 2h12–2h30 per arm at that throughput. Three-way concurrency is unmeasured. The fixed-choice records took about 12 minutes for three policies and the initial unrestricted ledger recorded 146 seconds for 48 replies. Scaling to 384 replies per policy gives about 19 minutes each, or 78 minutes sequentially for all four. Budget roughly 2h30–3h wall time with parallel training and evaluations if throughput holds, or 8–9h fully sequential. Resumes, service contention, and lower account concurrency can add time.
