---
license: mit
base_model: Qwen/Qwen3.5-4B
base_model_relation: adapter
library_name: peft
tags:
  - optics
  - lora
  - reinforcement-learning
---

# Lux Lens 4B V3.1 · {{arm}} · update 32

{{role}} The model selects one of eight optical starters for a camera brief and returns a JSON object with one integer `starter_id`. The fixed optical solver refines the selected starter and estimates simulated performance under the stated tolerance profile.

## Loading

The artifact attaches to text-only Qwen/Qwen3.5-4B at revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`. Install the pinned requirements, then call `python load_adapter.py . prompt.txt` with a camera brief using the frozen user-message format. For programmatic use, call `load_adapter.load_adapter(".")`. The script disables thinking in the chat template and demonstrates greedy decoding. Registered evaluation used unrestricted sampling with temperature 1, top-p 1 and 64 tokens.

## Training and export

Both arms used seed 17, rank-16 LoRA, Adam at 2e-5 and 64 updates of eight groups. Each group drew 64 digits from a 60% policy and 40% uniform mixture at target temperature 2. Both used the same digit-masked syntax objective. Separate calibration and historical clearance diagnostics selected common update 32 before confirmation. The PEFT representation preserves the exported weights exactly. For the 24 fused Q/K/V projections, concatenated A factors and block-diagonal B factors increase the representation rank to 48 and alpha to 96, preserving the original 32/16 scale and the exact deltas. The remaining modules retain rank 16. The output-head delta attaches to `lm_head`.

## Evaluation

This adapter achieved {{summary}} across 96 held-out synthetic briefs from 24 lineages. Untouched Qwen scored 78.43% yield. The manufacturing-aware arm gained 1.78 percentage points over nominal-only (95% CI [0.56, 3.08], paired p = 0.04580) and 5.54 points over untouched Qwen (95% CI [3.77, 7.28], paired p = 0.00052). The endpoint gives malformed or nominally infeasible selections zero yield. See the [scientific readout](https://github.com/yav-fi/lux-lens-4b/blob/main/research/v31/SCIENTIFIC_READOUT.md).

The panel is synthetic and deliberately balanced. Training used a single matched seed. The primary arm trailed the physics heuristic, and clearance-disagreement challenges regressed. Results do not establish performance on manufactured lenses. Local conversion audits and hosted sampler evaluation measure different properties. No hosted-logit equivalence is claimed for the PEFT loader.

## License and integrity

The original Lux adapter weights and accompanying project files are released under [MIT](LICENSE). Upstream Qwen components retain [Apache License 2.0](LICENSE-APACHE-2.0) and their [attribution](QWEN-NOTICE.md). This repository ships adapter weights only. Download the pinned [base checkpoint and tokenizer](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) separately. The public `receipt.json` records the raw and portable hashes and binds to the original export receipt by SHA-256. Run `shasum -a 256 -c SHA256SUMS` to check the files.
