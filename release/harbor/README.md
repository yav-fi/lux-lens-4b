# Lux Lens 4B V3.1 Harbor tasks

The ZIP contains 512 training presentations and 96 independent confirmation tasks. Each training profile occurs once in the frozen schedule, with one recorded update, slot, display order and ID permutation. Its 512 profile tasks span 388 physical pools, including 320 new pools (384 profile tasks) and 68 historical pools (128 profile tasks). Confirmation has 90 physical pools and 96 profile tasks, with 48 representative and 48 challenge briefs across 24 lineages. Each Harbor confirmation task uses the first of the two registered display orders. The manifest also records the second order and its prompt hash. The original archive preserves both orders, all completion seeds and the repeated samples. Calibration was used to select the checkpoint and is preserved in the reproduction archive.

The frozen user message is followed by the Harbor file submission instruction. Training during the study supplied a JSON prefix, sampled among eight legal digits and optimized LoRA weights using a matched GRPO and syntax objective. Harbor accepts one JSON file from an agent and applies cached labels in a separate verifier container. It does not run the original optimizer, pay for inference, or carry out a new tolerance simulation. The public ZIP includes hidden tests and oracle solutions for researchers. Keep these and the manifest outside the agent context. Use Harbor with support for separate verifier environments.

| Mode | Applies to | Scoring |
|---|---|---|
| `manufacturing-aware` (training default) | Training | Nominal reward plus certified centered tier bonus. Values can exceed 1 as in training. |
| `nominal-only` | Training | 1 if feasible, near miss otherwise. |
| `original-continuous` | Training | Historical V2 scalar reward, 0.05 + 0.95 × training-draw yield if feasible, 0.04 × near miss otherwise. |
| `confirmation-yield` (evaluation default) | Confirmation | Fraction passing on 128 independent scoring draws if feasible, zero otherwise. The hidden labels retain the original `development` field name and include the scoring stream and pass bits. |

Malformed, missing and unknown-ID submissions score zero. V3.1 nominal failures retain near-miss shaping in training. Confirmation failures score zero. A file has no provider stop reason, so the verifier applies the original JSON parser to the file content and cannot reconstruct provider termination metadata. The training oracle maximizes the default reward and confirmation oracle uses same-draw outcomes. Ties use the smallest displayed ID.

Run one smoke trial with Docker and a compatible Harbor version using `harbor trials start --path evaluation/<task-id> --agent oracle`. For direct local checks, set `LUX_SUBMISSION` and `LUX_VERIFIER_DIR` and invoke `sh tests/test.sh` from a task directory. The training verifier accepts `--mode nominal-only` or `--mode original-continuous` for direct comparisons. The manifest records task and pool identities, mappings, score modes, source hashes and member-file SHA-256 checksums.

Rebuild from an extracted closed-study archive with the release source overlaid and the pinned research environment installed. From that workspace run `./reproduce.sh harbor /path/to/v31-harbor.zip`. Public code is covered by the included MIT license.
