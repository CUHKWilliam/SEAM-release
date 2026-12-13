"""Typed geometry primitives and point-cloud helpers shared across SEAM."""

from __future__ import annotations

import numpy as np


class Vector:
    """3D direction vector with an optional point anchoring its axis."""

    def __init__(self, vec_or_x, y=None, z=None, *, origin: Point | None = None):
        if y is None:
            arr = np.asarray(vec_or_x, dtype=np.float64)
        else:
            arr = np.asarray([vec_or_x, y, z], dtype=np.float64)
        self.vector = arr.reshape(-1)
        self.origin = origin


class Points:
    """3D point cloud wrapper."""

    def __init__(self, pc):
        self.points = np.asarray(pc, dtype=np.float64)


class Point:
    """Single 3D point."""

    def __init__(self, pt):
        self.point = np.asarray(pt, dtype=np.float64).reshape(-1)


    def __add__(self, offset: Vector) -> Point:
        if not isinstance(offset, Vector):
            return NotImplemented
        if self.point.shape != (3,) or offset.vector.shape != (3,):
            raise ValueError("Point translation requires a 3D point and vector")
        return Point(self.point + offset.vector)


class Plane:
    """3D plane represented by its unit normal vector."""

    def __init__(self, normal):
        self.normal = np.asarray(normal, dtype=np.float64).reshape(-1)


def _as_points_array(pc) -> np.ndarray:
    arr = pc.points if isinstance(pc, Points) else np.asarray(pc, dtype=np.float64)
    if arr.ndim == 1:
        return arr.reshape(1, -1)
    return arr


def _canonical_unit(vec: np.ndarray) -> np.ndarray:
    vec = np.asarray(vec, dtype=np.float64).real.reshape(-1)
    norm = float(np.linalg.norm(vec))
    if norm < 1e-12:
        return np.zeros_like(vec)
    unit = vec / (norm + 1e-6)
    if unit[int(np.argmax(np.abs(unit)))] > 0:
        unit = -unit
    return unit


def normalize(vec) -> np.ndarray:
    """Return a unit vector, or zeros if the norm is degenerate."""
    arr = np.asarray(vec, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    return arr / norm if norm > 1e-12 else np.zeros_like(arr)


def process_point_cloud(points) -> np.ndarray:
    """Drop samples with NaN coordinates."""
    arr = np.asarray(points, dtype=np.float64)
    return arr[~np.isnan(arr).any(axis=-1)]


def read_part_cloud(environment, name: str, timestamp: int = -1) -> np.ndarray:
    """Read a named part point cloud from the environment history."""
    history = getattr(environment, "part_to_pts_dict_simulation", None)
    if history is None:
        history = environment.part_to_pts_dict
    if not history:
        raise ValueError("Environment point-cloud history is empty.")
    index = max(-len(history), timestamp) if timestamp < 0 else min(len(history) - 1, timestamp)
    return np.asarray(history[index][name], dtype=np.float64)


def centroid(pc) -> Point:
    """Return the centroid of a point cloud."""
    arr = _as_points_array(pc)
    return Point(np.mean(arr, axis=0))


def get_axis(pc) -> Vector:
    """Return the principal axis, anchored at the point cloud centroid."""
    arr = _as_points_array(pc)
    if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) < 2 or not np.isfinite(arr).all():
        raise ValueError("get_axis needs at least two finite 3D points")
    cov = np.cov(arr.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    if eigvals[-1] <= 0:
        raise ValueError("Coincident points do not define a rotation axis")
    axis = eigvecs[:, int(np.argmax(np.abs(eigvals)))]
    return Vector(_canonical_unit(axis), origin=centroid(arr))


def get_binormal(pc) -> Vector:
    """Return the secondary principal axis of a point cloud."""
    arr = _as_points_array(pc)
    cov = np.cov(arr.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    binormal = eigvecs[:, int(np.argsort(np.abs(eigvals))[1])]
    return Vector(_canonical_unit(binormal))


def get_plane(pc) -> Plane:
    """Return the fitted plane (smallest-variance normal) of a point cloud."""
    arr = _as_points_array(pc)
    cov = np.cov(arr.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    normal = eigvecs[:, int(np.argmin(eigvals))]
    norm = float(np.linalg.norm(normal)) + 1e-6
    return Plane(normal / norm)


def get_normal(pc) -> Vector:
    """Return the plane normal as a Vector."""
    return Vector(get_plane(pc).normal)
