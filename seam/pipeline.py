"""High-level SEAM execution pipeline connecting perception, vocabulary, and solver."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import read_part_cloud
from .programs import compile_cost_expression, load_stage_program
from .solver import NextGoalSolver
from .transforms import align_quaternion_hemisphere, pose2mat
from .vocabulary import build_vocabulary_bindings


@dataclass
class StageResult:
    """Solved subgoal pose and diagnostics for a single SEAM stage."""

    goal_pose: np.ndarray
    residuals: list[float]
    solve_seconds: float
    updated_clouds: dict[str, np.ndarray]


class SEAMPipeline:
    """Plan and execute multi-stage SEAM manipulation programs on any compatible scene."""

    def __init__(self, solver_config: dict | None = None):
        self.solver = NextGoalSolver(solver_config)

    def solve_stage_program(
        self,
        ee_pose,
        env,
        program_source: str,
        *,
        is_expression: bool = False,
        seed: int = 7,
        rotation_reference: int = -2,
    ) -> StageResult:
        """Solve one stage given either a `stage_*` Python program or a single cost expression."""
        start = np.asarray(ee_pose, dtype=np.float64)

        def get_point_cloud(name: str, timestamp: int = -1) -> np.ndarray:
            return read_part_cloud(env, name, timestamp)

        if rotation_reference != -2 and not 0 <= rotation_reference < len(env.part_to_pts_dict):
            raise ValueError("Use -2 or an existing absolute history index for rotation_reference")
        bindings = build_vocabulary_bindings(
            get_point_cloud, env=env, rotation_reference=rotation_reference
        )
        bindings["rotation_reference"] = rotation_reference
        if is_expression:
            constraints = [compile_cost_expression(program_source, bindings)]
        else:
            constraints = load_stage_program(program_source, bindings)

        if not constraints:
            raise ValueError("Stage program did not define any callable constraints.")

        np.random.seed(seed)
        goal_pose, debug = self.solver.solve(start, env, constraints)
        goal_pose = align_quaternion_hemisphere(goal_pose, start)

        delta = pose2mat((goal_pose[:3], goal_pose[3:])) @ np.linalg.inv(pose2mat((start[:3], start[3:])))
        updated_clouds = {
            name: (
                np.asarray(pts, dtype=np.float64) @ delta[:3, :3].T + delta[:3, 3]
                if name in env.moving_part_names
                else np.asarray(pts, dtype=np.float64).copy()
            )
            for name, pts in env.part_to_pts_dict[-1].items()
        }
        env.part_to_pts_dict.append(updated_clouds)
        try:
            residuals = [float(fn()) for fn in constraints]
            if not np.isfinite(residuals).all():
                raise ValueError("Non-finite residual at the solved pose")
        except Exception:
            env.part_to_pts_dict.pop()
            raise
        return StageResult(
            goal_pose=goal_pose,
            residuals=residuals,
            solve_seconds=float(debug["solve_seconds"]),
            updated_clouds=updated_clouds,
        )
