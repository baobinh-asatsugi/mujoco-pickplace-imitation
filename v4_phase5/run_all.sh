#!/usr/bin/env bash
# Rebuild all Phase 5 results (~10 min on 4 vCPUs). Policies are frozen; nothing is trained.
set -euo pipefail
export PYTHONPATH=$PWD MUJOCO_GL=${MUJOCO_GL:-osmesa} PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-osmesa}
python scripts/diagnose_cap.py; python scripts/intervene_cap.py; python scripts/feasibility.py
python scripts/evaluate_scenes.py; python scripts/make_figures.py; python -m pytest -q
