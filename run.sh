#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$root"

usage() {
    cat <<'HELP'
Usage: ./run.sh COMMAND

  demo                        Serve the local SEAM interactive studio on http://127.0.0.1:8766
  check                       Run unit tests, vocabulary checks, and numerical solver regressions
  sim [TASK] [OPTIONS...]     Run native MuJoCo / RoboSuite UR5e verification (lid | basket | pour | all)

Environment variables:
  SEAM_PYTHON                 Python interpreter to use (default: python3)
  MUJOCO_GL                   MuJoCo OpenGL backend for video recording (default: osmesa)
HELP
}

python_bin="${SEAM_PYTHON:-python3}"

run_checks() {
    export PYTHONPATH="$root:${PYTHONPATH:-}"
    "$python_bin" -m unittest discover -s tests -v
}

run_demo() {
    if [[ ! -d "$root/demo" || ! -f "$root/demo/index.html" ]]; then
        printf 'Local demo assets not found under %s/demo.\n' "$root" >&2
        printf 'Visit the hosted studio at https://cuhkwilliam.github.io/seam/#studio\n' >&2
        exit 1
    fi
    printf 'Serving SEAM Studio at http://127.0.0.1:8766/\n'
    exec "$python_bin" -m http.server 8766 --bind 127.0.0.1 --directory "$root/demo"
}

run_sim() {
    local task="${1:-all}"
    if (( $# )); then shift; fi
    exec bash "$root/reproduction/robosuite/run.sh" "$task" "$@"
}

mode="${1:-help}"
if (( $# )); then shift; fi
case "$mode" in
    demo) run_demo ;;
    check) run_checks ;;
    sim) run_sim "$@" ;;
    help|-h|--help) usage ;;
    *)
        printf 'Unknown command: %s\n' "$mode" >&2
        usage >&2
        exit 2
        ;;
esac
