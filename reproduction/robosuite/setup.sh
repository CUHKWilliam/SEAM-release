#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
venv="${SEAM_SIM_VENV:-$root/reproduction/runtime/venv}"
python_bin="${SEAM_PYTHON:-python3}"

if [[ ! -x "$venv/bin/python" ]]; then
    "$python_bin" -m venv "$venv"
fi

"$venv/bin/python" -m pip install --upgrade pip
"$venv/bin/python" -m pip install -e "$root[sim,dev]"
printf 'SEAM simulation environment ready at %s\n' "$venv"
