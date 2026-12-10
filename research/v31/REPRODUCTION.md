# V3.1 artifact preservation and reproduction

## Permanent model identity

Both arms are frozen at update 32 from untouched `Qwen/Qwen3.5-4B`, with matched training seed 17. The selected native sampler and optimizer IDs are in the selection and portable export receipts. The archived portable adapters use the pinned public base revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` and the exact cached base config, tokenizer, and chat template. Each receipt binds the original Tinker export files to the converted config and safetensors. The raw export has 498 FP32 tensors at trained rank 16. The portable export has 402 tensors across 201 text-model modules. The 24 fused Q/K/V projections use an exact rank-48 block representation with the original scale. The output-head adapter maps to `lm_head` and leaves the tied input embedding's delta absent. Use the saved adapter as an attachment to the pinned base for reproduction. [Export recovery](EXPORT_RECOVERY.md)

The audit checked both raw-export key sets, dimensions, ranks, finite values, and exact converted tensors against the pinned Transformers model layout. Hosted update-32 samplers served all completed V3.1 evaluations. Local artifact checks validate the adapter layout and factors, while hosted kernels, serving configuration and provider model snapshots can affect replayed logits. The portable exports preserve final inference weights, and the local journals document training. Full optimizer-state continuation requires the original provider optimizer checkpoints. The experiment is closed to further training or selection.

## Preserved archive

[Release inventory and archive checksums](../../release/PUBLISH.md) · [Root verification commands](../../README.md#offline-verification). The publication copy is distributed with `public-reproduction-manifest.json`. It preserves the frozen scientific files and includes third-party notices. The original tar and its `adapter-freeze.json` are retained privately.

The archive carries the raw and portable files for both selected arms, original and recovery seals, all V3.1 training journals and completed evaluation receipts, frozen rosters and independent scoring, the dependencies for replaying both legacy draw views, the pinned tokenizer snapshot and source. It contains no credentials, signed links, reserved final results, or full base-model weights. The latter remain separately obtainable at the pinned public revision. Source files, material fingerprints in the prescriptions, and protocol hashes identify the optics implementation.

An external reader needs the following components for the distinct reproduction levels.

| Component | Required evidence |
|---|---|
| Model attachment | Both adapter configs and safetensors, per-arm receipts, pinned public base weights and revision, tokenizer snapshot, chat template, compatible Transformers and PEFT. The original PEFT attachment was checked with PEFT 0.18.1 and the lock's Transformers 5.12.1. |
| Exact closed-study audit and rescoring | `outputs/v31/{freeze,roster,scoring,lineages,calibration-roster,confirmation-roster,confirmation-scoring}.json`, `outputs/v31/remote/{selection,export-recovery,report-recovery,results}.json`, `outputs/v31/remote/{nominal,yield}/update-*.json` and `progress.json`, `outputs/v31/remote/evaluation/` and the reservation ledger. Preserve all task and prompt identities, sample seeds, raw text, parsed choices, forced log probabilities and physical pass bits. |
| Legacy and clearance evidence | `outputs/v23/pilot/manifest.json` and its indexed development tasks, `outputs/v23/matched/development-fixed-choice/full-logprobs.jsonl`, `outputs/v28-full-development/rows.jsonl`, and `outputs/v30/evidence.json`. The historical Qwen runs are archived inputs. |
| Code and environment | The source inventory in the release manifest, original frozen source hashes, both recovery amendments, `uv.lock`, Python 3.12, pinned Optiland, NumPy, Transformers, Torch, renderer and Tinker versions. The repository HEAD at packaging is recorded separately from the original hash-verified code. Cached prompt rendering uses the bundled tokenizer. |
| Independent physics reconstruction and curriculum audit | In addition to the closed-study evidence, preserve original generation proposal envelopes, batch receipts and associated `replay-data` for each source named by `freeze.training_inventory`, plus historical training manifests and replay details, refinement settings, error streams, material data and solver versions. Cross-platform parity evidence is in `outputs/v31/cpu-host-2026-12-04/`. The closed archive supplies the exact selected frozen curriculum. The [generation companion](../../release/GENERATION.md) preserves the proposal and replay inventory. The local replay uses the pre-freeze inventory cutoff, verifies the reconstructed training roster against the seal, and repeats 128 independent scoring draws for one candidate. |
| Re-running hosted training or sampling | The exact schedule and matched seeds, provider base identity, Tinker renderer and serving/runtime versions where disclosed, training and sampler checkpoints, and fresh authorization. Bitwise identity across provider kernels or training seeds is outside the evidence. This is a reproducibility description for researchers, with no training action planned. |

To verify the archive, check its SHA-256 file in the same directory. Extract into an empty workspace. Install the pinned dependencies from `uv.lock` using `uv sync --frozen --extra training` and use the bundled cached tokenizer. The offline readout reconciles the recorded absolute source paths as relative paths in the extracted tree, verifying original hashes without rewriting the original freeze.

```sh
shasum -a 256 -c v31-update32-public-reproduction.tar.sha256
tar -xf v31-update32-public-reproduction.tar
uv sync --frozen --extra training
env PYTHONPATH=. HF_HUB_OFFLINE=1 HF_HUB_CACHE=.cache/huggingface/hub \
  MPLCONFIGDIR=.cache/matplotlib OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -B -m research.v31.release.readout
```

The offline readout independently recomputes unrestricted rates from actual response receipts, reconstructs both logged legacy scoring streams and the registered confirmation report, verifies nominal/yield training journals and checkpoint selection, and checks both adapter conversions. It needs no provider calls. [Scientific readout](SCIENTIFIC_READOUT.md)

## Optional hosted replay

Start from a second clean extraction and overlay the release scripts as described in the [root README](../../README.md#offline-verification). In that replay workspace, move `outputs/v31/remote` and `outputs/v31/permanent` to an unused directory outside the replay workspace to keep the historical receipts and exports intact. The hosted launcher requires both paths to be unused for the first run. It marks the replay workspace so retries reuse the same dollar reservation ledger and completed receipts. The separate runner uses the recovered PEFT exporter and typed engineering report path. After approval for the exact original plan hash and a Tinker account with the required access, the invocation is `./reproduce.sh hosted --authorize cb86d1e25b2a9a19b284e9ee067fe903fe6fbd4505651e05bb818c97e48f386f`. It uses the sealed schedule and provider-side base name and incurs training and sampling charges. A provider replay can differ from the recorded run. Offline and local modes use the sealed artifacts without contacting the hosted service.
