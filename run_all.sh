#!/usr/bin/env bash
# Reproduce every result from scratch on CPU (~10 min on 4 vCPUs).
set -euo pipefail
export MUJOCO_GL=${MUJOCO_GL:-osmesa} PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-osmesa}
python scripts/smoke_test.py
python scripts/collect_demos.py --train-episodes 200 --val-episodes 50
python scripts/train_bc.py --out checkpoints/bc.pt
python scripts/sweep_data.py
python scripts/dagger.py --init-demos 25 --iters 3 --rollouts 25
python scripts/evaluate.py --n-nominal 200 --n-robust 100
python scripts/make_figures.py
python scripts/make_video.py
python -m pytest -q
