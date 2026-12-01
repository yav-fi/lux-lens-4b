#!/bin/sh
set -eu
exec env PYTHONPATH=. MPLCONFIGDIR=.cache/matplotlib HF_HUB_OFFLINE=1 HF_HUB_CACHE=.cache/huggingface/hub .venv/bin/python research/v28-eval/evaluate.py "$@"
