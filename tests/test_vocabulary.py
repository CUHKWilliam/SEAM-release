"""Unit tests for SEAM geometry primitives and compositional cost vocabulary."""

import unittest
from types import SimpleNamespace

import numpy as np

from seam.geometry import Plane, Points, Vector, centroid, get_axis, get_binormal, get_plane
from seam.vocabulary import build_vocabulary_bindings, parallel_cost, perpendicular_cost


class TestGeometryAndVocabulary(unittest.TestCase):
    def test_parallel_and_perpendicular_with_lists_and_types(self):
        # Regression test: original SteamedBreadRobotics checked vec_or_plane2 twice in perpendicular_cost.
        self.assertAlmostEqual(perpendicular_cost([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]), 0.0, places=6)
        self.assertAlmostEqual(perpendicular_cost([1.0, 0.0, 0.0], [1.0, 0.0, 0.0]), 1.0, places=6)
        self.assertAlmostEqual(parallel_cost([0.0, 0.0, 1.0], [0.0, 0.0, -1.0]), 0.0, places=6)
        self.assertAlmostEqual(parallel_cost(Vector([0.0, 0.0, 1.0]), Plane([0.0, 0.0, 1.0])), 1.0, places=6)
        self.assertAlmostEqual(perpendicular_cost(Vector([0.0, 0.0, 1.0]), Plane([0.0, 0.0, 1.0])), 0.0, places=6)

    def test_pca_helpers(self):
        rng = np.random.default_rng(0)
        pts = np.column_stack([
            rng.normal(0.0, 1.0, size=200),
            rng.normal(0.0, 0.2, size=200),
            rng.normal(0.0, 0.02, size=200),
        ])
        axis = get_axis(Points(pts)).vector
        binormal = get_binormal(Points(pts)).vector
        plane_n = get_plane(Points(pts)).normal
        self.assertGreater(abs(axis[0]), 0.98)
        self.assertGreater(abs(binormal[1]), 0.95)
        self.assertGreater(abs(plane_n[2]), 0.98)
        self.assertEqual(centroid(pts).point.shape, (3,))

    def test_move_and_gripper_costs(self):
        clouds = {
            "gripper": np.array([[0.0, 0.0, 0.1]]),
            "cup": np.array([[0.0, 0.0, 0.0]]),
        }
        env = SimpleNamespace(grasp_state=-1)
        bindings = build_vocabulary_bindings(lambda name, idx=-1: clouds[name], env=env)
        self.assertAlmostEqual(bindings["move_cost"]("gripper", "cup", [0.0, 0.0, 0.1]), 0.0, places=6)
        self.assertAlmostEqual(bindings["move_cost"]("gripper", "cup", [0.0, 0.0, 0.0]), 0.1, places=6)
        self.assertEqual(bindings["gripper_close_cost"](), 0.0)
        self.assertEqual(env.grasp_state, 1)
        self.assertEqual(bindings["gripper_open_cost"](), 0.0)
        self.assertEqual(env.grasp_state, 0)


if __name__ == "__main__":
    unittest.main()
