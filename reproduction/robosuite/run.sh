#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
python_bin="${SEAM_PYTHON:-python3}"

export PYTHONPATH="$root:${PYTHONPATH:-}"
export NUMBA_DISABLE_JIT="${NUMBA_DISABLE_JIT:-1}"
export MUJOCO_GL="${MUJOCO_GL:-osmesa}"

exec "$python_bin" "$root/reproduction/robosuite/sim_runner.py" "$@"
