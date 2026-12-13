"""Numerical SE(3) subgoal solver for SEAM geometric-cost programs."""

from __future__ import annotations

import copy
import time
from types import SimpleNamespace

import numpy as np
from scipy.optimize import dual_annealing
from scipy.spatial.transform import Rotation

from .geometry import centroid
from .transforms import (
    align_quaternion_hemisphere,
    euler2quat,
    normalize_vars,
    pose2mat,
    quat2euler,
    unnormalize_vars,
)


class NextGoalSolver:
    """Optimize a 6-DoF end-effector subgoal pose via dual annealing + SLSQP."""

    def __init__(self, config: dict | None = None):
        defaults = {
            "pos_bounds": np.array([0.45, 0.45, 0.35], dtype=np.float64),
            "rot_bounds": np.array([1.8, 1.8, 1.8], dtype=np.float64),
            "sampling_maxfun": 5000,
            "minimizer_options": {"maxiter": 500},
            "constraint_weight": 600.0,
            "delta_weight": 0.0,
        }
        if config:
            defaults.update(config)
        self.config = defaults
        self.last_opt_result = None

    def solve(self, ee_pose, env, goal_constraints):
        """Solve for the next 7D end-effector pose `[x, y, z, qx, qy, qz, qw]`.

        Parameters
        ----------
        ee_pose : array-like of shape (7,)
            Current end-effector pose `[x, y, z, qx, qy, qz, qw]`.
        env : object
            Scene object exposing `part_to_pts_dict` (list of `{part: ndarray}`)
            and `moving_part_names` (collection of part names rigidly attached to the gripper).
        goal_constraints : list[Callable[[], float]]
            Zero-argument constraint callables evaluated against `env.part_to_pts_dict`.
        """
        valid_constraints = []
        for constraint in goal_constraints:
            initial = float(constraint())
            if initial == np.inf:  # Existing programs use +inf to disable an inapplicable term.
                continue
            if not np.isfinite(initial):
                raise ValueError("Non-finite constraint at the initial pose")
            valid_constraints.append(constraint)
        if not valid_constraints:
            raise ValueError("No active constraints for this stage")

        ee_pose = np.asarray(ee_pose, dtype=np.float64)
        ee_pose_homo = pose2mat((ee_pose[:3], ee_pose[3:]))
        ee_pose_euler = np.concatenate([ee_pose[:3], quat2euler(ee_pose[3:])])

        pos_bounds = np.asarray(self.config["pos_bounds"], dtype=np.float64)
        rot_bounds = np.asarray(self.config["rot_bounds"], dtype=np.float64)
        bounds_min = np.concatenate([ee_pose_euler[:3] - pos_bounds, ee_pose_euler[3:6] - rot_bounds])
        bounds_max = np.concatenate([ee_pose_euler[:3] + pos_bounds, ee_pose_euler[3:6] + rot_bounds])
        og_bounds = list(zip(bounds_min, bounds_max))
        unit_bounds = [(-1.0, 1.0)] * len(og_bounds)

        init_sol = normalize_vars(ee_pose_euler, og_bounds)
        centering_transform = np.linalg.inv(ee_pose_homo)
        centered_latest = {}
        for part_name, pts in env.part_to_pts_dict[-1].items():
            pts_arr = np.asarray(pts, dtype=np.float64)
            if part_name in env.moving_part_names:
                centered_latest[part_name] = pts_arr @ centering_transform[:3, :3].T + centering_transform[:3, 3]
            else:
                centered_latest[part_name] = pts_arr.copy()

        best_state = {"cost": float("inf"), "pose_euler": ee_pose_euler.copy()}
        weight = float(self.config["constraint_weight"])
        delta_weight = float(self.config["delta_weight"])

        def objective(opt_vars):
            opt_pose = unnormalize_vars(opt_vars, og_bounds)
            opt_homo = pose2mat((opt_pose[:3], euler2quat(opt_pose[3:])))

            cost = 0.0
            if delta_weight > 0.0:
                delta = opt_pose - ee_pose_euler
                delta[:3] *= 0.4
                delta[3:] *= 0.6
                cost += delta_weight * float(np.linalg.norm(delta))

            if valid_constraints:
                candidate_clouds = {}
                for part_name, pts in centered_latest.items():
                    if part_name in env.moving_part_names:
                        candidate_clouds[part_name] = pts @ opt_homo[:3, :3].T + opt_homo[:3, 3]
                    else:
                        candidate_clouds[part_name] = pts

                env.part_to_pts_dict.append(candidate_clouds)
                try:
                    subgoal_cost = 0.0
                    for constraint in valid_constraints:
                        violation = float(constraint())
                        if not np.isfinite(violation):
                            return np.inf
                        subgoal_cost += float(np.clip(violation, 0.0, 20000.0))
                    cost += weight * subgoal_cost
                finally:
                    env.part_to_pts_dict.pop()

            if cost < best_state["cost"]:
                best_state["cost"] = cost
                best_state["pose_euler"] = opt_pose.copy()
            return cost

        start_time = time.perf_counter()
        opt_result = dual_annealing(
            func=objective,
            bounds=unit_bounds,
            maxfun=int(self.config["sampling_maxfun"]),
            x0=init_sol,
            no_local_search=False,
            minimizer_kwargs={
                "method": "SLSQP",
                "options": dict(self.config["minimizer_options"]),
            },
        )
        solve_seconds = time.perf_counter() - start_time

        if not np.isfinite(best_state["cost"]):
            raise ValueError("No finite candidate for this stage")
        best_euler = best_state["pose_euler"]
        goal_pose = np.concatenate([best_euler[:3], euler2quat(best_euler[3:])])
        self.last_opt_result = copy.deepcopy(opt_result)
        return goal_pose, {
            "sol": best_euler,
            "cost": best_state["cost"],
            "solve_seconds": solve_seconds,
            "success": bool(opt_result.success),
        }


def build_gripper_frame_solver(config: dict | None = None, record: list | None = None):
    """Build a tabletop UR5e solver combining `move_cost` and signed wrist-frame alignment."""
    solver_cfg = {
        "pos_bounds": np.array([0.48, 0.48, 0.45]),
        "rot_bounds": np.array([1.85, 1.85, 1.85]),
        "sampling_maxfun": 5000,
        "minimizer_options": {"maxiter": 500},
    }
    if config:
        solver_cfg.update(config)
    solver = NextGoalSolver(solver_cfg)

    def solve(start, xyz, rotation, semantic=None, seed: int = 7):
        start = np.asarray(start, dtype=np.float64)
        xyz = np.asarray(xyz, dtype=np.float64)
        frame = np.array([[0.0, 0.0, 0.0], [0.08, 0.0, 0.0], [0.0, 0.08, 0.0]])
        initial = Rotation.from_quat(start[3:]).apply(frame) + start[:3]

        tilt = semantic.get("rotation") if semantic else None
        if tilt:
            axis = np.asarray(tilt["axis"], dtype=np.float64)
            angle = np.deg2rad(tilt["angle_deg"])
            cup_target = Rotation.from_rotvec(axis * angle) * Rotation.from_quat(tilt["base_quat"])
            rotation = cup_target * Rotation.from_quat(tilt["object_in_gripper"]).inv()

        desired = rotation.apply(frame) + xyz
        clouds = {"gripper": initial}
        moving = {"gripper"}

        if semantic:
            move = semantic["move"]
            source = move["source"]
            target = move["target"]
            if source != "gripper":
                clouds[source] = np.asarray(move["source_xyz"], dtype=np.float64).reshape(1, 3)
                moving.add(source)
            clouds[target] = np.asarray(move["target_xyz"], dtype=np.float64).reshape(1, 3)
            offset = np.asarray(move["offset"], dtype=np.float64)
        else:
            source, target = "gripper", "waypoint"
            clouds[target] = desired[:1]
            offset = np.zeros(3, dtype=np.float64)

        scene = SimpleNamespace(part_to_pts_dict=[clouds], moving_part_names=moving)

        def get_point_cloud(part, index):
            points = scene.part_to_pts_dict[index][part]
            return points[:1] if part == "gripper" else points

        def translation():
            obj_pc = get_point_cloud(source, -1)
            target_pc = get_point_cloud(target, -1)
            return float(np.linalg.norm(centroid(obj_pc).point - (centroid(target_pc).point + offset)))

        def alignment_cost():
            anchors = scene.part_to_pts_dict[-1]["gripper"]
            return float(np.linalg.norm((anchors[1:] - anchors[0]) - (desired[1:] - desired[0])))

        constraints = [translation, alignment_cost]
        if record is not None:
            evaluation = 0
            best = np.inf

            def trace_alignment():
                nonlocal evaluation, best
                alignment = alignment_cost()
                if len(scene.part_to_pts_dict) > 1:
                    evaluation += 1
                    value = 600.0 * (translation() + alignment)
                    if value < best:
                        best = value
                        points = scene.part_to_pts_dict[-1]["gripper"]
                        x_vec, y_vec = (points[1:] - points[0]) / 0.08
                        orientation = Rotation.from_matrix(np.column_stack((x_vec, y_vec, np.cross(x_vec, y_vec))))
                        record.append([evaluation, value, *points[0].tolist(), *orientation.as_quat().tolist()])
                return alignment

            constraints[1] = trace_alignment

        np.random.seed(seed)
        goal, _ = solver.solve(start, scene, constraints)
        rotation_delta = Rotation.from_quat(goal[3:]) * Rotation.from_quat(start[3:]).inv()
        scene.part_to_pts_dict.append({
            name: rotation_delta.apply(points - start[:3]) + goal[:3] if name in moving else points
            for name, points in clouds.items()
        })
        return goal, [translation(), alignment_cost()]

    return solve
