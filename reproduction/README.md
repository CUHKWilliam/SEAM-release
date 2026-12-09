# Simulation reproduction (MuJoCo / RoboSuite UR5e)

Run all commands from the `SEAM-release` repository root. The native verification suite executes the refactored `seam` solver (`seam.solver.NextGoalSolver`) and compositional cost vocabulary (`seam.vocabulary`) on a UR5e tabletop robot in MuJoCo / RoboSuite across three manipulation tasks:

1. **`lid`** — Grasp the lid knob, lift, align over the pot opening, place, and retract.
2. **`basket`** — Grasp the tabletop object, lift, align over the basket, release inside, and retract.
3. **`pour`** — Grasp the cup handle, lift, align above the bowl, tilt (`55°` then `105°`), and pour rigid MuJoCo particles into the bowl.

## Prerequisites (Linux)

Install Python 3.10+, FFmpeg (only needed when recording RGB videos), and headless OpenGL libraries for MuJoCo rendering:

```bash
sudo apt-get update
sudo apt-get install -y git python3 python3-venv ffmpeg libosmesa6-dev libglfw3 libgl1-mesa-glx
```

## Install the simulation environment

Create a virtual environment (or use an existing Conda environment with Python 3.10+) and install `seam-manip` with the `[sim]` extra:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[sim,dev]"
```

Or bootstrap the dedicated reproduction environment in one step:

```bash
reproduction/robosuite/setup.sh
```

## Run simulation verification

Run all three tasks headlessly (fast physics + solver verification, no video encoding):

```bash
./run.sh sim all --no-video
```

Record full 640×480 RGB videos, MuJoCo part segmentation overlays, and 3D `motion.json` traces (requires `MUJOCO_GL=osmesa` or `egl` and `ffmpeg`):

```bash
MUJOCO_GL=osmesa ./run.sh sim all
```

Run a single task with custom Python or output directory:

```bash
SEAM_PYTHON=/path/to/python ./run.sh sim pour --no-video --output reproduction/output/pour
```

If you have RoboCasa Sketchfab assets locally and want the Sketchfab basket mesh instead of the built-in procedural basket, pass `--assets /path/to/robocasa/assets/objects`.

## Acceptance criteria

| Task | Measured pass condition |
| --- | --- |
| `lid` | `xy_error_m < 0.024`, `height_error_m < 0.022`, `upright > 0.90` |
| `basket` | `xy_error_m < 0.060`, object resting inside basket (`0.82 < z < opening_z + top + 0.03`) |
| `pour` | `particles_in_bowl >= 5` out of 9 rigid MuJoCo particles |

Each task writes `run.json` (stage programs, solver residuals, tracking errors, and physical evidence) and `motion.json` (20 Hz joint/link/object/particle trajectories) under the output directory.
