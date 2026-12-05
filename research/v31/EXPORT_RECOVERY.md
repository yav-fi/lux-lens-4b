# V3.1 adapter export recovery

The original experiment froze under `cb86d1e25b2a9a19b284e9ee067fe903fe6fbd4505651e05bb818c97e48f386f`.
The recovery entry point reconstructs that plan and checks every frozen source hash.
The two recovery modules are in a subdirectory outside the original source glob.
The separate recovery receipt binds those modules, this amendment, the runner,
the pinned public base config, the saved checkpoint selection and the verified
completed training and calibration/clearance receipts. The original freeze,
checkpoint selection, evaluation sets, metrics and evaluator stay fixed.

The external export of nominal update 32 recorded rank 16 and alpha 32, with a
null base-model field and no safetensors metadata. Provider checkpoint metadata
identifies `Qwen/Qwen3.5-4B` at rank 16. The original export also uses split
linear-attention Q/K/V names and the Tinker `unembed_tokens` output head name.
Stock Transformers uses `in_proj_qkv` and `lm_head`. The recovery requires the
complete expected tensor set, rank, finite FP32 values and matching dimensions
against the cached, pinned public Qwen config. It rejects conflicting base
metadata or unsupported LoRA settings.

The portable output fuses Q/K/V by concatenating the three A factors and placing
the B factors on a block diagonal. The fused module uses rank 48 and alpha 96,
which preserves every original projection delta and the alpha/r scaling. Other
modules retain rank 16 and alpha 32. `unembed_tokens` maps to `lm_head` so the
output delta does not affect the tied input embedding. The output explicitly
names the supported text-model targets and the base revision
`851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`. Raw artifacts remain in their original
paths. Converted files and their provenance and checksums are in each selected
arm's `portable/` directory.

```sh
sh research/v31/run.sh export-recovery prepare
sh research/v31/run.sh export-recovery check
sh research/v31/run.sh export-recovery resume --authorization '<approved recovery SHA-256>'
```

The offline preparation stages the downloaded nominal adapter and reports the
uncached quote for missing rows. The authorized resume checks remote selected
checkpoint metadata and capacity, exports the selected manufacturing-aware
adapter, then evaluates legacy and independent confirmation using the original
selected sampler IDs. The evaluator reuses completed receipts on retry. Both
64-update training arms and all calibration and clearance rows are prerequisites
for this entry point. A missing or mismatched prerequisite stops recovery.
The scoring plan retains its original $60 cumulative token reservation cap.
The original reserved final panel is outside this entry point.
