"""SEAM compositional cost vocabulary and primitive geometric constraints."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Callable

import numpy as np

from .geometry import (
    Plane,
    Point,
    Points,
    Vector,
    centroid,
    get_axis,
    get_binormal,
    get_normal,
    get_plane,
    normalize,
)


def _as_vector_or_plane(value):
    if isinstance(value, (Vector, Plane)):
        return value
    return Vector(np.asarray(value, dtype=np.float64))


def parallel_cost(vec_or_plane1, vec_or_plane2) -> float:
    """Cost encouraging two vectors/planes to be parallel (0 when perfectly parallel)."""
    a = _as_vector_or_plane(vec_or_plane1)
    b = _as_vector_or_plane(vec_or_plane2)
    if isinstance(a, Plane) and isinstance(b, Plane):
        return float(1.0 - np.abs(np.dot(a.normal, b.normal)))
    if isinstance(a, Plane) and isinstance(b, Vector):
        return float(np.abs(np.dot(a.normal, b.vector)))
    if isinstance(a, Vector) and isinstance(b, Plane):
        return float(np.abs(np.dot(a.vector, b.normal)))
    return float(1.0 - np.abs(np.dot(a.vector, b.vector)))


def perpendicular_cost(vec_or_plane1, vec_or_plane2) -> float:
    """Cost encouraging two vectors/planes to be perpendicular (0 when orthogonal)."""
    a = _as_vector_or_plane(vec_or_plane1)
    b = _as_vector_or_plane(vec_or_plane2)
    if isinstance(a, Plane) and isinstance(b, Plane):
        return float(np.abs(np.dot(a.normal, b.normal)))
    if isinstance(a, Plane) and isinstance(b, Vector):
        return float(1.0 - np.abs(np.dot(a.normal, b.vector)))
    if isinstance(a, Vector) and isinstance(b, Plane):
        return float(1.0 - np.abs(np.dot(a.vector, b.normal)))
    return float(np.abs(np.dot(a.vector, b.vector)))


def above_cost(obj_pc, target_pc, height: float = 0.1) -> float:
    """Cost placing `obj_pc` centroid `height` meters above `target_pc` centroid."""
    dz = centroid(obj_pc).point[2] - centroid(target_pc).point[2] - height
    return float(abs(dz))


def aligned_cost(obj_pc, target_pc, axes: str = "xy") -> float:
    """Cost aligning `obj_pc` and `target_pc` centroids along the requested axes."""
    axis_map = {"x": 0, "y": 1, "z": 2}
    idx = [axis_map[ch] for ch in axes.lower()]
    diff = centroid(obj_pc).point[idx] - centroid(target_pc).point[idx]
    return float(np.linalg.norm(diff))


def near_cost(obj_pc, target_pc, threshold: float = 0.02) -> float:
    """Cost keeping two part centroids within `threshold` meters."""
    dist = float(np.linalg.norm(centroid(obj_pc).point - centroid(target_pc).point))
    return float(max(0.0, dist - threshold))


def attached_cost(obj_pc, target_pc) -> float:
    """Minimum point-to-point distance between two part clouds."""
    a = obj_pc.points if isinstance(obj_pc, Points) else np.asarray(obj_pc, dtype=np.float64)
    b = target_pc.points if isinstance(target_pc, Points) else np.asarray(target_pc, dtype=np.float64)
    a = a.reshape(-1, 3)
    b = b.reshape(-1, 3)
    dists = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
    return float(np.min(dists))


def rotated_cost(obj_pc, axis_pc, angle_deg: float, prev_obj_pc=None) -> float:
    """Score rotation around a point cloud principal axis or a direction vector."""
    curr = obj_pc.points if isinstance(obj_pc, Points) else np.asarray(obj_pc, dtype=np.float64)
    prev = curr if prev_obj_pc is None else (
        prev_obj_pc.points if isinstance(prev_obj_pc, Points) else np.asarray(prev_obj_pc, dtype=np.float64)
    )
    axis = axis_pc if isinstance(axis_pc, Vector) else get_axis(axis_pc)
    if axis.vector.shape != (3,) or not np.isfinite(axis.vector).all() or np.linalg.norm(axis.vector) < 1e-12:
        raise ValueError("Rotation requires a finite, nonzero 3D axis")
    if not np.isfinite(angle_deg):
        raise ValueError("Rotation angle must be finite")
    if axis.origin is None:
        axis_vec = normalize(axis.vector)
        origin = centroid(prev).point
    else:
        axis_vec = axis.vector
        origin = axis.origin.point
    angle_rad = np.radians(angle_deg)
    k_mat = np.array([
        [0.0, -axis_vec[2], axis_vec[1]],
        [axis_vec[2], 0.0, -axis_vec[0]],
        [-axis_vec[1], axis_vec[0], 0.0],
    ])
    rot = np.eye(3) + np.sin(angle_rad) * k_mat + (1.0 - np.cos(angle_rad)) * (k_mat @ k_mat)
    target = (prev - origin) @ rot.T + origin
    return float(np.linalg.norm(curr - target, axis=-1).mean())


def build_vocabulary_bindings(
    get_point_cloud: Callable[[str, int], np.ndarray],
    env=None,
    *,
    rotation_reference: int = -2,
) -> dict[str, object]:
    """Build the SEAM execution namespace bound to a scene point-cloud reader."""

    def get_point_clouds(part_name: str) -> Points:
        return Points(get_point_cloud(part_name, -1))

    def get_gripper_pos() -> Point:
        """The first gripper anchor is the tool center in a wrist-frame scene."""
        points = get_point_cloud("gripper", -1)
        return Point(np.asarray(points).reshape(-1, 3)[0])

    def move_cost(
        obj: Point | str,
        target: Point | str,
        relative_pos=None,
    ) -> float:
        """Compare points directly, retaining the 5 cm default for legacy name pairs."""
        if isinstance(obj, str) and isinstance(target, str):
            source = centroid(get_point_cloud(obj, -1))
            destination = centroid(get_point_cloud(target, -1))
            if relative_pos is None:
                relative_pos = (0.0, 0.0, 0.05)
        elif isinstance(obj, Point) and isinstance(target, Point):
            source, destination = obj, target
        else:
            raise TypeError("move_cost requires two Point values or two part names")
        offset = np.zeros(3) if relative_pos is None else np.asarray(relative_pos, dtype=float)
        for value in (source.point, destination.point, offset):
            if value.shape != (3,) or not np.isfinite(value).all():
                raise ValueError("move_cost expects finite 3D positions and offsets")
        return float(np.linalg.norm(source.point - (destination.point + offset)))

    def tilt_cost(obj: str, axis_part: str, angle: float) -> float:
        obj_pc = get_point_cloud(obj, -1)
        prev_pc = get_point_cloud(obj, -2)
        axis_pc = get_point_cloud(axis_part, -2)
        return rotated_cost(obj_pc, axis_pc, angle, prev_obj_pc=prev_pc)

    def rotate_cost(obj: str, axis_part: Vector, angle: float) -> float:
        """Score rotation in degrees from the reference pose around a Vector axis."""
        if isinstance(axis_part, str):
            # Keep programs generated before the vector interface executable.
            return tilt_cost(obj, axis_part, angle)
        if not isinstance(axis_part, Vector):
            raise TypeError("rotate_cost expects a Vector, such as the result of get_axis()")
        obj_pc = get_point_cloud(obj, -1)
        prev_pc = get_point_cloud(obj, rotation_reference)
        return rotated_cost(obj_pc, axis_part, angle, prev_obj_pc=prev_pc)

    def insert_cost(obj: str, hole: str) -> float:
        obj_pc = get_point_cloud(obj, -1)
        hole_pc = get_point_cloud(hole, -1)
        return (
            aligned_cost(obj_pc, hole_pc, "xy")
            + parallel_cost(get_axis(obj_pc), get_axis(hole_pc))
            + near_cost(obj_pc, hole_pc, 0.02)
            + attached_cost(obj_pc, hole_pc)
        )

    def stack_cost(obj: str, base: str) -> float:
        obj_pc = get_point_cloud(obj, -1)
        base_pc = get_point_cloud(base, -1)
        return (
            above_cost(obj_pc, base_pc, 0.05)
            + aligned_cost(obj_pc, base_pc, "xy")
            + parallel_cost(get_axis(obj_pc), get_axis(base_pc))
        )

    def pour_cost(source: str, target: str, tilt_angle: float = 45.0) -> float:
        spout_pc = get_point_cloud(f"spout_of_{source}", -1)
        opening_pc = get_point_cloud(f"opening_of_{target}", -1)
        handle_pc = get_point_cloud(f"handle_of_{source}", -2)
        source_pc = get_point_cloud(source, -1)
        prev_source_pc = get_point_cloud(source, -2)
        return (
            above_cost(spout_pc, opening_pc, 0.2)
            + aligned_cost(spout_pc, opening_pc, "xy")
            + rotated_cost(source_pc, handle_pc, tilt_angle, prev_obj_pc=prev_source_pc)
        )

    def push_cost(obj: str, direction, distance: float) -> float:
        obj_pc = get_point_cloud(obj, -1)
        prev_pc = get_point_cloud(obj, -2)
        gripper_pc = get_point_cloud("gripper", -1)
        movement = centroid(obj_pc).point - centroid(prev_pc).point
        dir_vec = normalize(np.asarray(direction, dtype=np.float64))
        colinear = 1.0 - abs(float(np.dot(normalize(movement), dir_vec)))
        dist_err = abs(float(np.linalg.norm(movement)) - float(distance))
        return float(colinear * 5.0 + dist_err + attached_cost(gripper_pc, obj_pc))

    def pull_cost(obj: str, direction, distance: float) -> float:
        return push_cost(obj, -np.asarray(direction, dtype=np.float64), distance)

    def open_prismatic_cost(obj: str, distance: float = 0.3) -> float:
        obj_pc = get_point_cloud(obj, -1)
        prev_pc = get_point_cloud(obj, -2)
        movement = centroid(obj_pc).point - centroid(prev_pc).point
        dir_vec = np.array([1.0, 0.0, 0.0])
        colinear = 1.0 - abs(float(np.dot(normalize(movement), dir_vec)))
        dist_err = abs(float(np.linalg.norm(movement)) - float(distance))
        return float(colinear + dist_err)

    def close_prismatic_cost(obj: str) -> float:
        obj_pc = get_point_cloud(obj, -1)
        initial_pc = get_point_cloud(obj, 0)
        return float(np.linalg.norm(centroid(obj_pc).point - centroid(initial_pc).point))

    def gripper_close_cost() -> float:
        if env is not None:
            env.grasp_state = 1
        return 0.0

    def gripper_open_cost() -> float:
        if env is not None:
            env.grasp_state = 0
        return 0.0

    return {
        "np": np,
        "Geometry": SimpleNamespace(Vector=Vector, Points=Points, Point=Point, Plane=Plane),
        "Vector": Vector,
        "Points": Points,
        "Point": Point,
        "Plane": Plane,
        "get_pc": get_point_cloud,
        "get_centroid": centroid,
        "get_gripper_pos": get_gripper_pos,
        "get_point_cloud": get_point_cloud,
        "get_point_clouds": get_point_clouds,
        "centroid": centroid,
        "get_axis": get_axis,
        "get_binormal": get_binormal,
        "get_plane": get_plane,
        "get_normal": get_normal,
        "normalize": normalize,
        "move_cost": move_cost,
        "parallel_cost": parallel_cost,
        "perpendicular_cost": perpendicular_cost,
        "above_cost": above_cost,
        "aligned_cost": aligned_cost,
        "near_cost": near_cost,
        "attached_cost": attached_cost,
        "rotated_cost": rotated_cost,
        "rotate_cost": rotate_cost,
        "tilt_cost": tilt_cost,
        "insert_cost": insert_cost,
        "stack_cost": stack_cost,
        "pour_cost": pour_cost,
        "push_cost": push_cost,
        "pull_cost": pull_cost,
        "open_prismatic_cost": open_prismatic_cost,
        "close_prismatic_cost": close_prismatic_cost,
        "gripper_close_cost": gripper_close_cost,
        "gripper_open_cost": gripper_open_cost,
        "close_gripper_cost": gripper_close_cost,
        "open_gripper_cost": gripper_open_cost,
    }
