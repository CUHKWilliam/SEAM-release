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

    def test_rotate_cost_with_reference_axis(self):
        spout = np.array([[3.0, 2.0, -1.0], [3.0, 2.0, 1.0]])
        reference = np.array([[4.0, 2.0, 0.0], [4.0, 2.0, 1.0]])
        current = np.array([[3.0, 3.0, 0.0], [3.0, 3.0, 1.0]])
        clouds = {("spout", -2): spout, ("body", -2): reference, ("body", -1): current}
        bindings = build_vocabulary_bindings(lambda part, frame: clouds[part, frame])
        axis = bindings["get_axis"](bindings["get_point_cloud"]("spout", -2))
        np.testing.assert_array_equal(axis.origin.point, [3.0, 2.0, 0.0])
        cost = bindings["rotate_cost"]("body", axis, -90.0)
        self.assertLess(cost, 3e-6)
        self.assertEqual(cost, bindings["rotate_cost"]("body", "spout", -90.0))
        self.assertEqual(cost, bindings["tilt_cost"]("body", "spout", -90.0))

    def test_typed_motion_and_legacy_clearance(self):
        points = {"gripper": [[0, 0, 0.1], [0.08, 0, 0.1]], "rim": [[0, 0, 0]]}
        api = build_vocabulary_bindings(lambda name, t: points[name])
        rim = api["get_centroid"](api["get_pc"]("rim", -1))
        self.assertEqual(api["move_cost"](rim, rim), 0)
        self.assertEqual(api["move_cost"](api["get_gripper_pos"](), rim + Vector(0, 0, 0.1)), 0)
        self.assertAlmostEqual(api["move_cost"]("rim", "rim"), 0.05)
        with self.assertRaises(TypeError):
            api["move_cost"](rim, "rim")
        with self.assertRaises(ValueError):
            api["move_cost"](rim, rim, [0, np.nan, 0])

    def test_absolute_pour_reference(self):
        def rotated(angle):
            radians = np.radians(angle)
            return np.array([[np.cos(radians), np.sin(radians), 0.0]])

        poses = [rotated(0), rotated(40), rotated(80)]
        api = build_vocabulary_bindings(lambda name, t: poses[t], rotation_reference=0)
        axis = get_axis([[0, 0, -1], [0, 0, 1]])
        self.assertLess(api["rotate_cost"]("body", axis, -80), 3e-6)
        with self.assertRaises(ValueError):
            api["rotate_cost"]("body", Vector(0, 0, 0), -80)
        with self.assertRaises(ValueError):
            get_axis([[1, 1, 1], [1, 1, 1]])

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
