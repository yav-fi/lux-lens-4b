#!/bin/sh
set -eu
cd "$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)"
mode=${1:-offline}
if [ "$#" -gt 0 ]; then shift; fi
export PYTHONPATH=. HF_HUB_OFFLINE=1 HF_HUB_CACHE=.cache/huggingface/hub
export MPLCONFIGDIR=.cache/matplotlib VECLIB_MAXIMUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python=${LUX_PYTHON:-.venv/bin/python}

case "$mode" in
    offline)
        [ "$#" -eq 1 ] || { echo 'Usage: ./reproduce.sh offline /path/to/adapter-freeze.json' >&2; exit 2; }
        "$python" -B -m release.integrity "$1"
        exec "$python" -B -m research.v31.release.readout
        ;;
    local) exec "$python" -B -m release.reconstruct "$@" ;;
    harbor) exec "$python" -B -m release.harbor_bundle "$@" ;;
    hosted) exec "$python" -B -m release.hosted "$@" ;;
    *) echo 'Usage: ./reproduce.sh {offline|local|harbor|hosted} [arguments]' >&2; exit 2 ;;
esac
