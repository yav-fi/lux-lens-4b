# V3.1 local preparation

The [protocol](PROTOCOL.md) defines the data gates, matched training loss,
checkpoint choice, and independent inference. All V3.1 outputs live under
`outputs/v31/`. The code handles only training, legacy development,
V3.0 clearance, and the new calibration and confirmation cohorts.

## Verify locally

```sh
sh research/v31/run.sh lineages
sh research/v31/run.sh smoke
env UV_CACHE_DIR=.cache/uv UV_TOOL_DIR=.cache/uv-tools uvx --offline ruff check research/v31
```

## Optical work

The original 100 proposals and the 25-proposal follow-up are separate receipts.
Run each once and inspect its per-route paired, optical-ablation, and reversal
counts before choosing a generator for larger runs. The original pilot's
implementation is also archived at `outputs/v31/pilot-optics.py`. Use that
copy to resume the original attempt set if its running process is interrupted.

```sh
sh research/v31/run.sh pilot --count 100 --workers 8
sh research/v31/run.sh calibrated diagnostic --count 25 --workers 3
```

The six-proposal targeted retry uses a separate training-only output tree.
It tests restricted apertures on the large-clearance group and a controlled
focus-versus-clearance tradeoff. It requires the first 100 attempts to finish.

```sh
sh research/v31/run.sh targeted --workers 3
```

The first margin diagnostic is archived under `outputs/v31/margins/`. Its
four-proposal recheck uses a separate output tree and verifies the pupil margin
at every nominal field and wavelength before attempting a tolerance reversal.
It retains the original qualification rules.

```sh
sh research/v31/run.sh margins diagnostic --workers 8
sh research/v31/run.sh margins diagnostic --guard-spacer --workers 4
sh research/v31/run.sh shape-probe
```

The 24 representative calibration proposals can be generated independently of
challenge qualification. This command skips the five unused indices in each
calibration parent block.

```sh
for start in 0 8 16 24 32 40 48 56; do
  sh research/v31/run.sh calibrated calibration --start "$start" --count 3 --workers 3 || exit
done
sh research/v31/run.sh calibration-roster
sh research/v31/run.sh score-calibration --workers 2
```

The development-only oracle sensitivity has its own cache and result files.

```sh
sh research/v31/run.sh oracle --wide-gap-only --workers 1
sh research/v31/run.sh oracle --workers 6
```

Once the local mechanism diagnostic supports scaling, use disjoint ranges of
indices. These commands show the calibrated route, which remains conditional
on verified coverage. A confirmation lineage occupies eight proposal slots.
The first three are representative and the rest are challenge attempts.

```sh
sh research/v31/run.sh calibrated train --start 25 --count 250 --workers 8
sh research/v31/run.sh calibrated calibration --count 64 --workers 8
sh research/v31/run.sh calibrated confirmation --count 256 --workers 8
```

The composite recipe draws from the separately verified shape, alignment,
focus, clearance-disagreement and spacer routes. The bounded batches below
measure their transfer to more training parents and to independent parents.

```sh
sh research/v31/run.sh expansion train --start 0 --count 20 --workers 6
sh research/v31/run.sh expansion confirmation --guard-spacer --start 0 --count 32 --workers 4
sh research/v31/run.sh expansion train --guard-spacer --start 0 --count 100 --workers 6
sh research/v31/run.sh status --recipe expansion-spacer
```

The first 20 training proposals use the archived `outputs/v31/expansion-optics.py`
runner if interrupted. Subsequent guarded ranges use the current runner and a
separate output tree. Resume a range with the same flags and indices.

Selection reports quota failures without writing a roster. Generate more
local proposals if the audited qualification rates justify it. Once all
quotas pass, generate the independent scoring builds and freeze the receipt.
Use `--recipe margins-recheck` or `--recipe margins-spacer` if the independent
challenge proposals come from that margin recipe. These paths can use qualified training proposals
across the completed local diagnostics.

```sh
sh research/v31/run.sh select --recipe calibrated
sh research/v31/run.sh score --workers 8
sh research/v31/run.sh plan
sh research/v31/run.sh freeze
```

Select `--recipe expansion-spacer` when the roster uses confirmation proposals
from the guarded spacer expansion. The roster check recomputes disjoint best
sets and the physical identity of each nominated pair from the saved draws.

## Remote execution after explicit approval

The freeze command prints the exact hash and uncached quote. Once the
user has authorized that hash and checked checkpoint storage capacity, pass
the hash string to the runner. A rerun with the same frozen plan resumes
the most recent optimizer state and reuses complete scoring receipts.

```sh
sh research/v31/run.sh execute --authorization '<approved freeze SHA-256>'
```

The runner saves both arms, freezes the selected common dose, exports both
portable LoRA adapters, and runs independent confirmation. Export receipts
store SHA-256 checksums and model identifiers. Store the local
`outputs/v31/permanent/` directory with the experiment release.
