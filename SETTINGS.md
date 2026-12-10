# Frozen V3.1 settings

## Model and optimization

- Hosted base `Qwen/Qwen3.5-4B` and `qwen3_5_disable_thinking` renderer. The portable base, tokenizer and chat template are pinned to public revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`.
- Both arms use LoRA rank 16, training seed 17, 64 updates with eight groups per update, Adam learning rate 2e-5, β = (0.9, 0.95) and gradient norm clipping at 1. Both selected exports correspond to update 32. Portable rank 48 and alpha 96 represent 24 fused Q/K/V layers exactly, retaining the trained 32/16 scale. The PEFT export has 402 tensors across 201 text-model modules.
- The eight legal digits follow the supplied spaced JSON prefix. The per-prompt policy is softmax of the digit log probabilities divided by 2. Each group draws 64 IID actions using shared random streams from μ = 0.6π_old + 0.4U₈. Each advantage is sampled reward minus the mean of the other 63 rewards.
- Group loss is −mean[Aᵢ πθ(aᵢ)/μ(aᵢ)] + 0.025 KL(U₈ ‖ πθ). The behavior distribution and advantages are held fixed for differentiation. The importance numerator remains differentiable. Each update uses one snapshot. Two matched rows per update teacher-force a uniformly selected digit and apply mean negative log likelihood to opener, closing brace and termination. The prompt and digit are masked. Syntax weight is capped at 0.1 and the weighted syntax gradient bound at 25% of GRPO in output-logit space.

## Optical labels and rewards

- Optiland 0.6.3, bounded 25-trial refinement including the initial design, 128-sample nominal pupils with 256-sample borderline checks and 256-sample retained nominal labels. Check geometry, EFL, f-number, track length, pupil throughput and MTF. Draw purposes are independent and shared across candidates within a comparison. New V3.1 qualification uses 8 construction, 16 replication, 32 qualification and 128 independent scoring builds where applicable. Historical inputs retain their original streams.
- Nominal reward is 1 on feasibility and 0.5 / (1 + 12√v) otherwise, where v is the final optimizer violation. The manufacturing-aware arm adds min(0.45, 1.25 × fresh minimum gap) × (I[high] − number high / number nominally feasible) to every feasible candidate in a certified pool. Others receive zero bonus. The nominal arm always has zero bonus. Certification requires a gap of at least 0.25 on construction and replication, at least 0.15 on fresh qualification, and BH q = 0.05 over proposed cuts using their maximum cross-tier exact paired p-value.
- The earlier continuous-yield environment uses 0.05 + 0.95 × simulated yield for feasible choices and 0.04 × near miss otherwise. Independent V3.1 confirmation uses raw simulated yield with zero for invalid or infeasible selections.

## Curriculum and selection

512 profile presentations per arm over 388 unique physical pools. Historical contributes 128 profiles on 68 pools. New data contributes 384 profiles on 320 pools, including 128 shape, 71 alignment, 53 clearance disagreement, 4 focus and 128 reversal profiles on 64 dual-profile pools. There are 281 nominally informative and 244 manufacturing-reward-bearing groups (172 new and 72 historical). One focus presentation carries a verified manufacturing bonus. Per-step display and digit mappings are deterministic and matched.

Evaluate doses 32, 48 and 64 on 24 separate calibration briefs with 8 unrestricted completions per order and on 24 historical V3.0 clearance briefs with the forced-prefix probe. Require 96% calibration validity in both arms and at least 96.4249% manufacturing-arm clearance-conditional yield. Choose the earliest common dose within one point of the best mean unrestricted calibration yield. Use all three doses for ranking if no dose is eligible and record guard failures. All doses were eligible. Update 32 led at 94.27% mean calibration yield. The sampler IDs were frozen before portable export and independent confirmation.

## Confirmation and inference

Four strata (shape, alignment, clearance disagreement and profile reversal), six synthetic parent lineages per stratum. Each lineage has two representative and two challenge briefs. Evaluate each brief in two display orders (rotations 0 and 4) with 24 matched seeded completions per order, at temperature 1, top-p 1 and at most 64 tokens. Validity requires a clean stopped completion and one legal integer ID in the strict JSON object. The forced-prefix probe normalizes probability over legal digits and conditions on feasibility for the selection diagnostic.

Average orders and briefs within lineages, then weight lineages equally. Compare manufacturing-aware with nominal-only first, then with untouched Qwen contingent on a positive first comparison passing the two-sided 0.05 test. Paired sign flips use 199,999 configurations and a plus-one correction, or exact enumeration at ≤16 units. The percentile 95% CI uses 10,000 within-stratum parent bootstrap replicates. Registered statistics seed is 311203. Other reports include exclusions by challenge stratum and a coarser power-layout sensitivity. [Protocol](research/v31/PROTOCOL.md) · [Readout](research/v31/SCIENTIFIC_READOUT.md)

## Study identifiers

These are canonical JSON envelope digests. The [release inventory](release/PUBLISH.md) lists byte-level artifact checksums.

| Envelope | SHA-256 |
|---|---|
| Original plan / freeze | `cb86d1e25b2a9a19b284e9ee067fe903fe6fbd4505651e05bb818c97e48f386f` |
| Roster | `154d566090f2b2329c6f721e35cf301043b6f9a969ff6b7f5d032652eed48b7b` |
| Combined scoring | `e7b6297927cb9887d160b2ad817f62f54fc735ef4055371df9df8ca012cfc06a` |
| Rendered training schedule | `4f140710e5ed047cee31da75333c6a1114fefd60dcf8f1d09ca43454fbc0fac5` |
| Matched selection | `66e7d1dc0fb43da6929f2f08ee555b1f3d3063c76f5c9897579d5870fa5b1341` |
| Export recovery | `790441fd4b3a9e56b97691d7e465ff9d76707c5efdb9b888fd4cc816d9312be0` |
| Report recovery | `058d2b1b22ac18daabb806cfccedbd79f6dd63a7e4ff6eeafc33208d52669fa4` |
| Registered results | `609a76481a8943677993fc2adafcdb0710652f0bb6140b530bdcdb5ad32e7cdc` |
| Reconstructed scientific evidence | `b2cc4f62fe9db6400946d3907b5eba4fb3ffe69d820ee1238b69a1143dcd9379` |
