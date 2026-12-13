"""Numerical regression tests for NextGoalSolver and SEAMPipeline."""

import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from seam.pipeline import SEAMPipeline
from seam.solver import build_gripper_frame_solver

ROOT = Path(__file__).resolve().parents[1]


class TestSolver(unittest.TestCase):
    def test_failed_stage_does_not_change_history(self):
        env = SimpleNamespace(part_to_pts_dict=[{"part": np.zeros((1, 3))}], moving_part_names={"part"})
        pipeline = SEAMPipeline({"sampling_maxfun": 8})
        pose = [0, 0, 0, 0, 0, 0, 1]
        for value in ("np.nan", "np.inf", "-np.inf"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                pipeline.solve_stage_program(pose, env, value, is_expression=True)
            self.assertEqual(len(env.part_to_pts_dict), 1)

    def test_gripper_frame_solver_converges(self):
        trace = []
        solve = build_gripper_frame_solver(record=trace)
        start = np.array([-0.10, -0.08, 0.95, *Rotation.from_euler("x", np.pi).as_quat()])
        target_xyz = np.array([0.12, 0.10, 0.98])
        target_rot = Rotation.from_euler("xyz", [np.pi, 0.35, 0.0])
        semantic = {
            "move": {
                "source": "gripper",
                "target": "pot opening",
                "source_xyz": start[:3].tolist(),
                "target_xyz": [0.12, 0.10, 0.88],
                "offset": [0.0, 0.0, 0.10],
            }
        }
        goal, costs = solve(start, target_xyz, target_rot, semantic)
        self.assertLess(costs[0], 1e-3)
        self.assertLess(costs[1], 1e-3)
        self.assertLess(np.linalg.norm(goal[:3] - target_xyz), 2e-3)
        self.assertGreater(len(trace), 1)

    def test_cached_pour_stage_programs(self):
        pour_dir = ROOT / "vlm_query" / "pour_water_from_cup_to_bowl"
        scene_data = json.loads((pour_dir / "scene.json").read_text())
        clouds = {k: np.asarray(v, dtype=np.float64) for k, v in scene_data["clouds"].items()}
        env = SimpleNamespace(
            part_to_pts_dict=[clouds],
            moving_part_names={"the spout of the cup", "the body of the cup"},
        )
        pipeline = SEAMPipeline({
            "pos_bounds": np.array([0.45, 0.45, 0.30]),
            "rot_bounds": np.array([1.8, 1.8, 1.8]),
            "sampling_maxfun": 4000,
            "minimizer_options": {"maxiter": 1000},
        })
        align_res = pipeline.solve_stage_program(
            scene_data["pose"], env, (pour_dir / "align.py").read_text(), seed=7
        )
        self.assertTrue(np.all(np.isfinite(align_res.residuals)))
        self.assertLess(max(align_res.residuals), 5e-2)

        tilt_res = pipeline.solve_stage_program(
            align_res.goal_pose, env, (pour_dir / "tilt.py").read_text(), seed=7
        )
        self.assertTrue(np.all(np.isfinite(tilt_res.residuals)))
        self.assertLess(tilt_res.residuals[-1], 5e-2)


if __name__ == "__main__":
    unittest.main()
