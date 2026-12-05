# V3.1 offline report recovery

The authorized export recovery wrote both portable adapters and all 96 legacy
and 576 independent confirmation receipts. Report assembly failed when the
engineering baseline handed the original optical heuristic a serialized brief.
The heuristic expects a validated `Requirements` model.

The report-only entry point passes temporary copies of the engineering records
with typed briefs to the frozen report function. The original heuristic,
grading, cohort membership, tests, selection, freeze and export-recovery seal
remain intact. The finalizer checks the previous seals, completed evaluations,
and portable adapter receipts before writing the registered report. A separate
report-recovery receipt records input and output hashes. Missing receipts cause
an error. The entry point uses no model service or sampling client.

```sh
env PYTHONPATH=. HF_HUB_OFFLINE=1 HF_HUB_CACHE=.cache/huggingface/hub \
  MPLCONFIGDIR=.cache/matplotlib OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -B -m research.v31.report_recovery.finalize
```
