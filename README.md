# Lux Lens 4B

Lux studies whether a small language model can learn **manufacturing-aware optical starter selection**. Given a camera brief, a numerical tolerance profile and eight candidate lens prescriptions, Qwen3.5-4B selects one starter as JSON. A bounded 25-trial Optiland solver refines the design. Nominal checks and simulated tolerance draws grade the finished prescription.

**Canonical research publication:** [Lux Lens 4B](https://yavinfickel.com/work/lux-lens)

## V3.1 results

The registered endpoint is unrestricted simulated manufacturing yield on an independent panel of 96 briefs across 24 synthetic lineages. Malformed and nominally infeasible selections receive zero. The common dose was selected on separate calibration and historical clearance diagnostics.

| Update-32 model or comparator | Yield | JSON validity |
|---|---:|---:|
| Manufacturing-aware GRPO | **83.97%** | 99.78% |
| Nominal-only GRPO | 82.19% | 99.89% |
| Untouched Qwen3.5-4B | 78.43% | 95.23% |

The manufacturing-aware arm gained **1.78 percentage points** over nominal-only (95% CI 0.56 to 3.08 pp, paired p = 0.04580) and **5.54 points** over untouched Qwen (95% CI 3.77 to 7.28 pp, paired p = 0.00052). Both adapters share the base, seed, curriculum, action mappings, optimizer and syntax loss. The manufacturing-aware arm alone receives a bonus that ranks feasible starters by certified yield tiers. See the [scientific readout](research/v31/SCIENTIFIC_READOUT.md) and [frozen protocol](research/v31/PROTOCOL.md).

The primary policy trailed the physical heuristic by 1.84 points and regressed on clearance-disagreement challenges. The panel is synthetic, the tolerance profiles are provisional, and one matched seed cannot establish retraining variance or real-world manufacturing performance. The original reserved evaluation was separate and remains unrun.

## Architecture and layout

Optical generation, bounded refinement and paired tolerance draws produce frozen labels. Matched GRPO samples legal digit actions using cached rewards. Separate calibration selects the common dose. The project freezes both hosted sampler IDs and exports their adapters before evaluating those hosted samplers and the untouched base on independent confirmation.

| Path | Contents |
|---|---|
| [SETTINGS.md](SETTINGS.md) | Pinned settings, reward formulas, selection rule and study hashes |
| [lux_frontier/](lux_frontier/) | Optical environment, simulation and original cached grader |
| [research/v31/](research/v31/) | Frozen method, recovery amendments and readout implementation |
| [Research methods notes](research/METHODS_NOTES.md) | Historical optical checks, task generation details and Cooke grading example |
| [archive/original-publication/](archive/original-publication/) | Ava Zhou’s archived interactive report and demonstrations |
| [release/](release/) | Harbor exporter, model loader, release utilities and recorded trajectories |

[Harbor environment documentation](release/harbor/README.md) · [Model artifacts and loading](release/models/README.md) · [Archive and release inventory](release/PUBLISH.md) · [Recorded trajectories](release/evidence/README.md)

[V3.1 release and checksums](https://github.com/yav-fi/lux-lens-4b/releases/tag/v3.1-update32) · [Harbor ZIP](https://github.com/yav-fi/lux-lens-4b/releases/download/v3.1-update32/v31-harbor.zip) · [reproduction tar](https://github.com/yav-fi/lux-lens-4b/releases/download/v3.1-update32/v31-update32-public-reproduction.tar) · [generation companion](https://github.com/yav-fi/lux-lens-4b/releases/download/v3.1-update32/v31-generation-evidence.tar.gz)

## Offline verification

Use Python 3.12 and [uv](https://docs.astral.sh/uv/) with the archived `uv.lock`. Optiland 0.6.3 and NumPy run locally. The training extra installs Torch, Transformers, the Qwen renderer and Tinker client for readout compatibility. Dependency installation may need the package index or a populated cache. Integrity checks and readout run without API credentials.

From an empty workspace, with the release assets in a separate download directory and the release source checked out separately:

```sh
downloads=/path/to/downloaded/release-assets
source_tree=/path/to/lux-lens-4b-checkout
(cd "$downloads" && shasum -a 256 -c v31-update32-public-reproduction.tar.sha256)
tar -xf "$downloads/v31-update32-public-reproduction.tar"
cp -R "$source_tree/release" .
cp "$source_tree/reproduce.sh" .
uv sync --frozen --extra training --python 3.12
./reproduce.sh offline "$downloads/public-reproduction-manifest.json"
```

For local task-production replay, verify and unpack the generation companion into the same workspace and run `./reproduce.sh local`. To regenerate Harbor, use `./reproduce.sh harbor /path/to/v31-harbor.zip`. The research-era standalone readout remains available inside the archive. Optional hosted reproduction requires a fresh replay workspace, a Tinker account and explicit approval for the exact frozen hash. See the [reproduction notes](research/v31/REPRODUCTION.md) and [generation companion](release/GENERATION.md).

## Load an adapter

[Manufacturing-aware adapter](https://huggingface.co/yavin/lux-lens-4b-manufacturing-aware-v3.1/tree/71f2b8b1bdff0d7910e1eb35f1f52fc54d18e2b4) · [Nominal-only adapter](https://huggingface.co/yavin/lux-lens-4b-nominal-only-v3.1/tree/a47c9dc402d0a9d105926a5b3341ccb61fb3934e)

Install `torch==2.12.0`, `transformers==5.12.1` and `peft==0.18.1` in a model environment. Download the selected adapter or use the archived `outputs/v31/permanent/{yield,nominal}-032/portable` directory. Pass the path and a frozen optical user prompt to the included loader.

```sh
python release/models/load_adapter.py /path/to/portable release/evidence/training-prompt.txt
```

The loader pins the Qwen base revision and disables thinking. The primary artifact is manufacturing-aware and the nominal-only artifact is the matched control. The release ships adapter weights only. The Lux-trained adapters, original code, task environments, documentation and website use the [MIT license](LICENSE). The upstream Qwen base, tokenizer and chat template retain Apache 2.0. See the [third-party notices](THIRD_PARTY.md).
