"""Pose conversion and variable-normalization helpers for SEAM."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def quat2mat(quaternion) -> np.ndarray:
    """Convert an (x, y, z, w) quaternion to a 3x3 rotation matrix."""
    return Rotation.from_quat(np.asarray(quaternion, dtype=np.float64)).as_matrix()


def euler2quat(euler) -> np.ndarray:
    """Convert XYZ Euler angles (radians) to an (x, y, z, w) quaternion."""
    return Rotation.from_euler("xyz", np.asarray(euler, dtype=np.float64)).as_quat()


def quat2euler(quat) -> np.ndarray:
    """Convert an (x, y, z, w) quaternion to XYZ Euler angles (radians)."""
    return Rotation.from_quat(np.asarray(quat, dtype=np.float64)).as_euler("xyz")


def pose2mat(pose) -> np.ndarray:
    """Convert a (position, quaternion) pair into a 4x4 homogeneous matrix."""
    pos = np.asarray(pose[0], dtype=np.float64)
    quat = np.asarray(pose[1], dtype=np.float64)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = quat2mat(quat)
    mat[:3, 3] = pos
    return mat


def normalize_vars(variables, og_bounds) -> np.ndarray:
    """Map variables from `og_bounds` to [-1, 1]."""
    arr = np.asarray(variables, dtype=np.float64)
    normalized = np.empty_like(arr)
    for i, (b_min, b_max) in enumerate(og_bounds):
        normalized[i] = (arr[i] - b_min) / (b_max - b_min) * 2.0 - 1.0
    return normalized


def unnormalize_vars(normalized_vars, og_bounds) -> np.ndarray:
    """Map variables from [-1, 1] back to `og_bounds`."""
    arr = np.asarray(normalized_vars, dtype=np.float64)
    variables = np.empty_like(arr)
    for i, (b_min, b_max) in enumerate(og_bounds):
        variables[i] = (arr[i] + 1.0) / 2.0 * (b_max - b_min) + b_min
    return variables


def align_quaternion_hemisphere(goal_pose, reference_pose) -> np.ndarray:
    """Keep the goal quaternion in the same hemisphere as the reference pose."""
    aligned = np.asarray(goal_pose, dtype=np.float64).copy()
    if float(np.dot(aligned[3:], reference_pose[3:])) < 0.0:
        aligned[3:] *= -1.0
    return aligned
