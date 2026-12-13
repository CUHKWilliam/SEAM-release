# SEAM

**Rethinking Intermediate Representation for VLM-based Robot Manipulation** *(CVPR 2026)*

Weiliang Tang, Jialin Gao, Jia-Hui Pan, Gang Wang, Li Erran Li, Yun-Hui Liu, Mingyu Ding, Pheng-Ann Heng, Chi-Wing Fu

[Paper (CVPR 2026)](https://openaccess.thecvf.com/content/CVPR2026/papers/Tang_Rethinking_Intermediate_Representation_for_VLM-based_Robot_Manipulation_CVPR_2026_paper.pdf) · [arXiv](https://arxiv.org/abs/2511.19315) · [Project Page & Studio](https://cuhkwilliam.github.io/seam/) · [GeoManip (Predecessor)](https://github.com/CUHKWilliam/GeoManip-release)

SEAM gives a vision-language model a compact, typed vocabulary (`get_axis`, `get_plane`, `centroid`, `move_cost`, `parallel_cost`, `perpendicular_cost`, `rotate_cost`, `tilt_cost`, …) for composing geometric manipulation costs, grounds named object parts via retrieval-augmented few-shot segmentation, and optimizes 6-DoF end-effector subgoals with `NextGoalSolver`.

---

## Relationship to GeoManip

SEAM is the direct follow-up to **[GeoManip](https://github.com/CUHKWilliam/GeoManip-release)** ([Project Page](https://geoconstraintmanip.github.io/) · [Paper](https://arxiv.org/abs/2501.09783)):

- **Shared foundation**: Both frameworks formulate robot manipulation as geometric constraints over 3D object parts and solve for robot poses by numerical optimization.
- **What SEAM changes**: Instead of generating raw low-level keypoint Python code from scratch per task, SEAM introduces a **compositional intermediate representation** (typed geometry helpers + elementary cost functions) and **retrieval-augmented part grounding** (matching named part phrases against a support database).
- This repository follows the same modular structure, one-command runner (`bash run.sh`), and simulation-verification workflow as [GeoManip-release](https://github.com/CUHKWilliam/GeoManip-release).

---

## Installation

### 1. Core package (solver, vocabulary, programs, RAG retriever)

Requires **Python 3.10+**.

```bash
git clone https://github.com/CUHKWilliam/SEAM-release.git
cd SEAM-release
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
```

Run the unit tests and numerical solver checks immediately (no simulator or API key required):

```bash
bash run.sh check
```

### Compose a stage

Use two points for a distance cost. Apply offsets in meters with a `Vector`. A pair of
part names still accepts the historical 5 cm default clearance. Two explicit points
default to zero clearance.

```python
from seam.pipeline import SEAMPipeline

# The environment provides world-frame point clouds and the names moving with the tool.
pipeline = SEAMPipeline()
expression = """(
    move_cost(
        get_centroid(get_pc('lid center', -1)),
        get_centroid(get_pc('teapot opening', -1)) + Vector(0, 0, 0.012),
    )
)"""
# Run in a scene with these part names and a measured [x, y, z, qx, qy, qz, qw] pose.
result = pipeline.solve_stage_program(pose, env, expression, is_expression=True)
```

Use `get_gripper_pos()` for the tool center. A wrist-frame cloud stores its origin
first. In a candidate evaluation, `-1` selects the candidate and `-2` the stage
input. For a sequence with absolute angles, save the history index just before
tilting and reuse it for both the axis and the rotating body.

```python
tilt_start = len(env.part_to_pts_dict) - 1
for angle in (-40, -80):
    expression = f"rotate_cost('cup body', get_axis(get_pc('cup spout', rotation_reference)), {angle})"
    result = pipeline.solve_stage_program(
        pose, env, expression, is_expression=True, rotation_reference=tilt_start,
    )
    pose = result.goal_pose
```

`get_axis` anchors the direction at the cloud centroid. A direction supplied
without an origin rotates around the reference object's centroid. Angles are
in degrees. Execute gripper actions once after reaching the solved pose.
Stage programs and expressions execute Python and require trusted inputs.

The [Studio](https://cuhkwilliam.github.io/seam/#studio) shows the semantic
program alongside a live tabletop pose solve. Its adapter uses captured part
anchors and signed wrist-frame alignment. MuJoCo execution is recorded.
The cached point-cloud regression in `tests/test_solver.py` exercises the
full scene program path.

### 2. VLM constraint generation (optional)

Install the VLM extra and export your OpenAI-compatible API credentials:

```bash
pip install -e ".[vlm]"
export SEAM_VLM_API_KEY="your-api-key"
export SEAM_VLM_BASE_URL="https://api.openai.com/v1"   # optional
export SEAM_VLM_MODEL="gpt-4o"                         # optional
```

### 3. Few-shot part perception (optional)

```bash
pip install -e ".[perception]"
```

Place support RGB/mask pairs under `database/<part_name>/` (each `image.png` paired with `image.png_mask.png`) to use `seam.perception.SupportRetriever`.

### 4. MuJoCo / RoboSuite UR5e simulation

On Ubuntu 22.04 / Linux, install system OpenGL/FFmpeg packages and the `[sim]` extra:

```bash
sudo apt-get update
sudo apt-get install -y ffmpeg libosmesa6-dev libglfw3 libgl1-mesa-glx
pip install -e ".[sim]"
```

See [reproduction/README.md](reproduction/README.md) for full details, Conda usage, and headless rendering options.

---

## Quick start

Run commands from the repository root:

| Command | Result |
| --- | --- |
| `bash run.sh check` | Run unit tests covering SEAM geometry, cost vocabulary, RAG retrieval, and `NextGoalSolver` on cached stages. |
| `bash run.sh sim all --no-video` | Verify all three UR5e tabletop tasks (`lid`, `basket`, `pour`) headlessly in MuJoCo / RoboSuite. |
| `MUJOCO_GL=osmesa bash run.sh sim all` | Run all three UR5e tasks and record RGB videos, MuJoCo part masks, and 3D `motion.json` traces. |
| `bash run.sh sim pour --no-video` | Verify a single task (`lid`, `basket`, or `pour`). |
| `bash run.sh demo` | Serve the local SEAM interactive studio if `demo/` is populated, or use the [hosted studio](https://cuhkwilliam.github.io/seam/#studio). |

---

## Repository layout

| Path | Contents |
| --- | --- |
| `seam/geometry.py` | Typed geometry primitives (`Point`, `Points`, `Vector`, `Plane`) and point-cloud helpers (`centroid`, `get_axis`, `get_binormal`, `get_plane`) |
| `seam/vocabulary.py` | SEAM compositional cost functions (`move_cost`, `parallel_cost`, `perpendicular_cost`, `rotate_cost`, `tilt_cost`, `insert_cost`, `stack_cost`, `pour_cost`, …) |
| `seam/solver.py` | `NextGoalSolver` (dual annealing + SLSQP) and UR5e gripper-frame solver |
| `seam/transforms.py` | SE(3) pose/quaternion utilities and bound normalization |
| `seam/programs.py` | Stage program loader, `<answer>` extractor, and safe compiler |
| `seam/perception.py` | Retrieval-augmented part grounding (`SupportRetriever` with token overlap + edit distance) |
| `seam/generator.py` | VLM compositional constraint generator using environment-variable credentials |
| `seam/pipeline.py` | End-to-end `SEAMPipeline` connecting vocabulary, programs, and solver |
| `knowledge_database/` | Canonical SEAM vocabulary specification and RAG action templates |
| `configs/` | Secret-free YAML templates for RoboSuite and real-world UR5 deployment |
| `vlm_query/` | Cached SEAM stage constraint programs (e.g., `pour_water_from_cup_to_bowl`) |
| `reproduction/` | Native MuJoCo / RoboSuite UR5e verification runner, setup scripts, and guide |
| `tests/` | Unit and numerical solver regression tests |

---

## Simulation verification

All three UR5e tabletop tasks (`lid`, `basket`, `pour`) are verified end-to-end in MuJoCo / RoboSuite using `seam.solver.build_gripper_frame_solver`:

- **`lid`**: Grasps the lid knob, aligns over the pot opening, seats the lid (`xy_error < 2.4 cm`, `height_error < 2.2 cm`, `upright > 0.90`), and retracts.
- **`basket`**: Grasps the tabletop object, aligns over the basket opening, drops it inside (`xy_error < 6.0 cm`), and retracts.
- **`pour`**: Grasps the cup handle, aligns above the bowl, tilts (`55°` → `105°`), and pours rigid MuJoCo particles into the bowl (`>= 5 / 9` particles).

See [reproduction/README.md](reproduction/README.md) for reproduction commands and acceptance thresholds, and [NOTICE.md](NOTICE.md) for attribution and third-party notices.

---

## Citation

If you find SEAM useful in your research, please cite our CVPR 2026 paper (and consider citing its predecessor [GeoManip](https://github.com/CUHKWilliam/GeoManip-release)):

```bibtex
@inproceedings{tang2026seam,
  title={Rethinking Intermediate Representation for VLM-based Robot Manipulation},
  author={Tang, Weiliang and Gao, Jialin and Pan, Jia-Hui and Wang, Gang and Li, Li Erran and Liu, Yun-Hui and Ding, Mingyu and Heng, Pheng-Ann and Fu, Chi-Wing},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2026}
}

@article{tang2025geomanip,
  title={GeoManip: Geometric Constraints as General Interfaces for Robot Manipulation},
  author={Tang, Weiliang and Pan, Jia-Hui and Liu, Yun-Hui and Tomizuka, Masayoshi and Li, Li Erran and Fu, Chi-Wing and Ding, Mingyu},
  journal={arXiv preprint arXiv:2501.09783},
  year={2025}
}
```
