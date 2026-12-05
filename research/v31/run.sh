#!/bin/sh
set -eu

stage=${1:?Usage: sh research/v31/run.sh STAGE [OPTIONS]}
shift
case "$stage" in
  pilot) module=optics; set -- pilot "$@" ;;
  lineages) module=lineages ;;
  calibrated) module=calibrated ;;
  targeted) module=targeted ;;
  margins) module=margins ;;
  shape-probe) module=shape_probe ;;
  focus-probe) module=focus_probe ;;
  expansion) module=expansion ;;
  amended) module=amended_generation ;;
  oracle) module=oracle ;;
  cpu-shard) module=cpu_shard ;;
  select|score|calibration-roster|score-calibration|confirmation-roster|score-confirmation|status|assess) module=freeze; set -- "$stage" "$@" ;;
  plan|freeze|execute) module=experiment; set -- "$stage" "$@" ;;
  export-recovery) module=recovery.resume ;;
  smoke) module=smoke ;;
  *) printf 'Unknown V3.1 stage: %s\n' "$stage" >&2; exit 2 ;;
esac

if [ "$stage" = pilot ] && [ -f outputs/v31/pilot-optics.py ]; then
  exec env PYTHONPATH=. VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 .venv/bin/python -B outputs/v31/pilot-optics.py "$@"
fi
if [ "$stage" = calibrated ] && [ -f outputs/v31/calibrated-optics.py ]; then
  exec env PYTHONPATH=. VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 .venv/bin/python -B outputs/v31/calibrated-optics.py "$@"
fi

exec env PYTHONPATH=. HF_HUB_OFFLINE=1 HF_HUB_CACHE=.cache/huggingface/hub \
  MPLCONFIGDIR=.cache/matplotlib VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  OMP_NUM_THREADS=1 .venv/bin/python -B -m "research.v31.$module" "$@"
