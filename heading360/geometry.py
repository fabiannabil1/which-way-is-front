"""Angles and oriented-box geometry.

Conventions: angles in radians, image coordinates (x to the right, y down), heading = atan2(dy, dx).
An oriented bounding box (OBB) is given by its 4 corner points (4x2 array), so the code does not depend on the
angle convention of a particular detector (Ultralytics, MMRotate, ... use different xywhr ranges).
"""
from __future__ import annotations

import math

import numpy as np

TAU = 2.0 * math.pi


def wrap_2pi(a):
    """Angle in [0, 2pi)."""
    return np.mod(a, TAU)


def wrap_pi(a):
    """Angle in [-pi, pi)."""
    return (a + math.pi) % TAU - math.pi


def angle_dist(a, b):
    """Absolute shortest difference between two angles, in [0, pi]."""
    return np.abs(np.arctan2(np.sin(np.asarray(a) - np.asarray(b)), np.cos(np.asarray(a) - np.asarray(b))))


def obb_center(poly) -> np.ndarray:
    return np.asarray(poly, float).reshape(4, 2).mean(0)


def obb_length(poly) -> float:
    """Length of the longest side of the box."""
    p = np.asarray(poly, float).reshape(4, 2)
    return float(np.max(np.linalg.norm(np.diff(np.vstack([p, p[:1]]), axis=0), axis=1)))


def obb_axis(poly) -> float:
    """Angle of the long axis of the box, modulo pi (in [0, pi))."""
    p = np.asarray(poly, float).reshape(4, 2)
    e1, e2 = p[1] - p[0], p[2] - p[1]
    a1, a2 = math.atan2(e1[1], e1[0]) % math.pi, math.atan2(e2[1], e2[0]) % math.pi
    return a1 if np.hypot(*e1) >= np.hypot(*e2) else a2


def point_in_obb(pt, poly) -> bool:
    p = np.asarray(poly, float).reshape(4, 2)
    x, y = pt
    inside = False
    for i in range(4):
        (x1, y1), (x2, y2) = p[i], p[(i + 1) % 4]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1:
            inside = not inside
    return inside


def heading_from_front(poly, front_xy) -> float | None:
    """Per-frame 360-degree heading ("B0"): the long axis of the robot box, signed towards the detected front part."""
    if front_xy is None:
        return None
    v = np.asarray(front_xy, float) - obb_center(poly)
    if np.hypot(*v) < 1e-6:
        return None
    a = obb_axis(poly)
    u = np.array([math.cos(a), math.sin(a)])
    return float(wrap_2pi(a if u @ v >= 0 else a + math.pi))


def snap_to_axis(axis: float, reference: float) -> float:
    """Of the two directions of an axis (axis, axis + pi), the one closest to `reference`."""
    return axis if angle_dist(axis, reference) <= math.pi / 2 else (axis + math.pi) % TAU
