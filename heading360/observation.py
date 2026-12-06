"""Detections of a two-class oriented detector (robot body + front part) and their association into one observation.

A frame's detections are a list of `Detection`. `associate()` picks the robot and attaches the best front part to it,
giving an `Observation` (or None if no robot is detected). All estimators in this package consume `Observation`s.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass

import numpy as np

from .geometry import heading_from_front, obb_axis, obb_center, obb_length, point_in_obb

DEFAULT_ROBOT_CLASSES = ("robot",)
DEFAULT_FRONT_CLASSES = ("front", "depan")  # 'depan' = class name of the bundled weights


@dataclass
class Detection:
    cls: str
    conf: float
    poly: np.ndarray  # 4x2 corner points

    @property
    def center(self) -> np.ndarray:
        return obb_center(self.poly)


@dataclass
class Observation:
    """One robot in one frame."""
    poly: np.ndarray
    conf: float
    center: np.ndarray
    axis: float                 # long axis of the box, modulo pi
    length: float               # longest side of the box (px)
    front_xy: np.ndarray | None = None
    front_conf: float = 0.0

    @property
    def front_heading(self) -> float | None:
        """Per-frame heading from the front part (method "B0"), or None if no front part was matched."""
        return heading_from_front(self.poly, self.front_xy)


def _as_set(x):
    return {x} if isinstance(x, str) else set(x)


def associate(detections, robot_classes=DEFAULT_ROBOT_CLASSES, front_classes=DEFAULT_FRONT_CLASSES,
              max_front_dist=1.0) -> Observation | None:
    """Single robot: take the robot detection with the highest confidence and attach a front part to it.

    A front part qualifies if its center lies inside the robot box or within `max_front_dist` x robot length of the
    robot center; among those, one inside the box is preferred, then higher confidence, then smaller distance.
    """
    rc, fc = _as_set(robot_classes), _as_set(front_classes)
    robots = [d for d in detections if d.cls in rc]
    if not robots:
        return None
    rb = max(robots, key=lambda d: d.conf)
    poly = np.asarray(rb.poly, float).reshape(4, 2)
    c = obb_center(poly); L = obb_length(poly)
    o = Observation(poly=poly, conf=float(rb.conf), center=c, axis=obb_axis(poly), length=L)
    best, best_score = None, 1e18
    for d in detections:
        if d.cls not in fc:
            continue
        p = obb_center(d.poly); dist = float(np.linalg.norm(p - c)); inside = point_in_obb(p, poly)
        if not (inside or dist <= max_front_dist * L):
            continue
        score = dist - (1e6 if inside else 0.0) - 1e3 * d.conf
        if score < best_score:
            best, best_score = d, score
    if best is not None:
        o.front_xy = obb_center(best.poly); o.front_conf = float(best.conf)
    return o


def from_ultralytics(result) -> list[Detection]:
    """Detections from one Ultralytics OBB result (`model(frame)[0]`)."""
    if result.obb is None or len(result.obb) == 0:
        return []
    names = result.names
    polys = result.obb.xyxyxyxy.cpu().numpy(); cls = result.obb.cls.cpu().numpy().astype(int); conf = result.obb.conf.cpu().numpy()
    return [Detection(names[int(k)], float(s), p.reshape(4, 2)) for p, k, s in zip(polys, cls, conf)]


POLY_COLS = ["x1", "y1", "x2", "y2", "x3", "y3", "x4", "y4"]


def read_detections_csv(path) -> dict[int, list[Detection]]:
    """CSV with columns frame, cls, conf, x1, y1, ..., x4, y4 (other columns are ignored) -> {frame: [Detection]}."""
    out: dict[int, list[Detection]] = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            out.setdefault(int(r["frame"]), []).append(
                Detection(r["cls"], float(r["conf"]), np.array([float(r[c]) for c in POLY_COLS]).reshape(4, 2)))
    return out
