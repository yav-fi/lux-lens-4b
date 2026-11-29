#!/bin/sh
set -eu
case "${1:-}" in intermediate|fixed|sampled|report) ;; *) echo 'Usage: evaluate.sh intermediate [ARM] | fixed ARM --execute | sampled POLICY --execute | report' >&2; exit 2 ;; esac
exec rtk proxy env PYTHONPATH=. MPLCONFIGDIR=.cache/matplotlib HF_HUB_OFFLINE=1 HF_HUB_CACHE=.cache/huggingface/hub .venv/bin/python research/matched40/pilot.py "$@"
