# Lux Lens 4B V3.1 Harbor tasks

The bundle contains 680 environments from the frozen study. Pool counts are distinct within each cohort. Legacy profiles share physical pools across tolerance profiles.

| Cohort | Environments | Physical pools | Role |
|---|---:|---:|---|
| `train` | 512 | 388 | One presentation per frozen training profile, with its scheduled ID and display permutations |
| `calibration` | 24 | 24 | Common checkpoint selection, with 128 independent-of-training draws per feasible candidate |
| `legacy` | 24 | 12 | Previously inspected historical development, with archived labels and fresh 32-draw rescoring |
| `clearance` | 24 | 24 | Previously scored V3.0 historical clearance diagnostic used for V3.1 checkpoint selection |
| `confirmation` | 96 | 90 | The registered independent confirmation, 48 representative and 48 challenge briefs across 24 lineages |

Each evaluation environment displays the first registered order. The second exact user message is retained in `tests/alternate-prompt.txt`. The manifest binds both user messages and their rendered token hashes. Candidate IDs are unchanged by display rotation. Training includes 320 new physical pools (384 profiles) and 68 historical pools (128 profiles). Each training profile appears once.

Harbor appends a submission-file instruction to the frozen user message and grades it using the separate verifier image and cached labels. The original experiment used the hosted model, sampled fixed action groups in training, and used sampled or forced-prefix evaluation. Harbor provides no provider stop metadata and one file does not measure sampling variation, prompt-order effects, or lineage uncertainty. Keep the oracle, verifier cache and manifest out of agent context.

| Scoring mode | Cohort | Scoring |
|---|---|---|
| `manufacturing-aware` (default), `nominal-only` | Train | V3.1 nominal or nominal plus the certified centered tier bonus. The latter can exceed 1. |
| `original-continuous` | Train | Historical V2 continuous scalar, 0.05 + 0.95 × training-draw yield if feasible, 0.04 × near miss otherwise. |
| `calibration-yield` (default) | Calibration | Unrestricted raw simulated yield. The registered selection combines it with JSON validity. |
| `json-validity`, `nominal-feasibility` | Calibration and legacy | Legal JSON ID or nominal feasibility indicator, respectively. |
| `legacy-archived-yield` (default), `legacy-fresh-yield` | Legacy | Unrestricted raw simulated yield on the archived or fresh development stream. |
| `legacy-archived-pass`, `legacy-fresh-pass` | Legacy | Frozen yield-threshold pass indicator on the respective development stream. |
| `clearance-action` (default) | Clearance | Yield of one feasible selection. This single-action score is a Harbor adaptation of the historical diagnostic. |
| `clearance-forced-conditional` | Clearance | Submit `{"forced_logps":[...]}` with eight finite log probabilities in numeric ID order. Returns the original expected yield conditional on a feasible digit. |
| `confirmation-yield` (default) | Confirmation | Fraction of 128 independent scoring draws passing for a feasible choice. |

Malformed, missing and unknown-ID submissions score zero. Raw yield and pass modes assign zero to nominal failures. Training retains nominal near-miss shaping. Each oracle maximizes the default cached score, using the smallest displayed ID in a tie.

In a compatible Docker and Harbor installation, run `harbor trials start --path confirmation/<task-id> --agent oracle`. For a local shell check, set `LUX_SUBMISSION` and `LUX_VERIFIER_DIR` and run `sh tests/test.sh` from a task directory. Pass `--mode <mode>` to test another supported contract.

Rebuild with `./reproduce.sh harbor /path/to/v31-harbor.zip` from an extracted study archive with the release source and pinned environment. The ZIP includes the project MIT license. The missing original reserved final panel is outside this bundle.
