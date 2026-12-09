"""SEAM: Compositional intermediate representation and geometric-cost solver for VLM-based manipulation."""

from .geometry import Plane, Point, Points, Vector, centroid, get_axis, get_binormal, get_plane
from .programs import compile_cost_expression, load_stage_program, strip_debug_traces
from .solver import NextGoalSolver, build_gripper_frame_solver
from .vocabulary import build_vocabulary_bindings

__all__ = [
    "NextGoalSolver",
    "Plane",
    "Point",
    "Points",
    "Vector",
    "build_gripper_frame_solver",
    "build_vocabulary_bindings",
    "centroid",
    "compile_cost_expression",
    "get_axis",
    "get_binormal",
    "get_plane",
    "load_stage_program",
    "strip_debug_traces",
]
