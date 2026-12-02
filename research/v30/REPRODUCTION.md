# V3.0 preservation and reproduction

## Permanent model preservation

Export both update-36 adapters as portable weights before their 30-day milestone TTL. Preserve the complete files for each adapter, including the weight tensors and adapter configuration, the model revision or provider snapshot identifier where available, tokenizer revision and files, renderer and dependency versions, and SHA-256 checksums. Record the nominal-only and yield-aware sampler and optimizer milestone IDs, exact update count, base snapshot, seeds, and source commit. Keep a separately restorable copy of each optimizer milestone for training recovery where the provider supports it. An optimizer resume needs training state and optimizer data in addition to adapter weights. Preserve the final sampler and optimizer records through the fellowship evaluation.

Checkpoint URIs and signed download links are references with limited lifetimes. Preserve the downloaded bytes and verify that each adapter loads with its recorded base and tokenizer. Archive the permissions and export method used, without including credentials or signed URLs. Hardware and hosted kernels can introduce numerical differences across replays. Record provider/runtime metadata where available. [Tinker checkpoint documentation](https://tinker-docs.thinkingmachines.ai/tinker/howto/checkpoints/)

## Publish the report inputs

- Preserve the source commit, `uv.lock`, Python and platform versions, original protocol, amendment, `research/v30/freeze.json`, and checksums for the release files. Record the exact underlying task grader, simulator and material catalog versions, including the material hashes in the prescriptions.
- Preserve `outputs/v30/evidence.json`, `diagnostics.json`, `offline-plan-original.json`, `offline-plan.json`, and the realized `plan.json`. The evidence contains the supplemental task payloads, registered pairs, qualification and scoring pass bits, the fresh legacy pass bits, and training qualification draws and tiers. Include the exact 143 training and 24 legacy-development task payloads, their original cached optical outcomes, and the source manifests listed below. Preserve replay details and simulator inputs if the release promises ray-tracing and tolerance-simulation reproduction in addition to rescoring.
- Preserve `outputs/v30/eval-legacy/*.json` and `eval-supplement/*.json`, plus `results.json`. Raw evaluation receipts retain task and order, arm and checkpoint, fixed-path joint and token log probabilities where available, and unrestricted completions, seeds, stop reasons, parse status and choices. Include the prompt tokens, display orders and ID maps or the exact frozen inputs and renderer that regenerate them, as well as the fixed tails and sample settings. Keep the archived untouched legacy rows, which support joint-path scoring and unrestricted rescoring.
- Preserve `outputs/v30/nominal-journal.jsonl`, `yield-journal.jsonl`, `training-runs.jsonl`, `nominal-progress.json`, `yield-progress.json`, and `token-reservations.jsonl`. These establish the policy samples, confirmed updates, checkpoints and any recovery attempts. Retain the real milestone metadata and checksummed adapter files with the release.

## Inputs required by the current loader

Preserve these paths relative to the repository root for a clean-checkout replay, or provide a self-contained bundle with the same task and archive contents and a documented loader.

| Paths under `outputs/` | Purpose |
| --- | --- |
| `v23/pilot/manifest.json` and indexed training and development `tasks/`; `v24/{new-train,precision-train}/manifest.json` and indexed training `tasks/`; `v24/optical-screen.json` | Original rosters and qualification used by the loader |
| `v26/expanded/{plan,expanded-data}.json`; `v26/{expansion-002,expansion-003}/manifest.json` and indexed training `tasks/` | Exact V2.6 roster and expansion inputs used by V3 |
| `v23/matched/development-fixed-choice/full-logprobs.jsonl` | Untouched compact probe records used to verify prompt tokens and tasks |
| `v28-full-development/rows.jsonl`; `v29/plan.json` | Archived untouched evaluation and the integrity reference for its source rows |

For the historical diagnostic rebuild, also preserve `v28-full-development/plan.jsonl`, `v28/{nominal,yield}/{plan.json,ledger.jsonl,evaluation.jsonl}`, `v28-diagnostic/spaced-digit-probes.jsonl`, and the V2.9 arm journals and `eval-{36,72,108}` receipts. Include pinned tokenizer assets or their immutable source revision for offline prompt rendering. The report can be rebuilt from the saved receipts and frozen inputs without sampler access. The reserved final panel and its outcomes are outside the release bundle.
