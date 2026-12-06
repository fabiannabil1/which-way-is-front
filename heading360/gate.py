"""Label-free gate against false robot detections (paper 5).

When the robot is hidden, a detector may take static objects at the image border (or the occluder itself) for the
robot. Two online rules, applied before any heading estimator:

* `DistractorMap`: in frames with two or more robot detections, every robot detection other than the best one and
  more than `sep` px away from it is recorded as a distractor location. Robot detections within `rad` px of a
  location recorded at least `n_min` times are dropped, unless they are within `near` px of the last accepted robot.
* `JumpGate`: rejects an observation whose center jumps further than `vmax` px/frame x gap (+0.15 robot length) from
  the last accepted one, or whose length is outside `size` x the median of the last 15 lengths. If `n_re` consecutive
  rejected observations agree with each other, the track is re-acquired (the robot really moved).

`DetectionGate` combines both with `associate()`.
"""
from __future__ import annotations

import numpy as np

from .geometry import obb_center, obb_length
from .observation import DEFAULT_FRONT_CLASSES, DEFAULT_ROBOT_CLASSES, Observation, _as_set, associate


class DistractorMap:
    def __init__(self, sep=100.0, rad=60.0, n_min=10, near=60.0, robot_classes=DEFAULT_ROBOT_CLASSES):
        self.sep, self.rad, self.n_min, self.near = sep, rad, n_min, near
        self.rc = _as_set(robot_classes)
        self.D = np.zeros((0, 2)); self.last = None

    def filter(self, detections):
        """Detections of one frame -> the same list without robot detections at known distractor locations."""
        rob = sorted((d for d in detections if d.cls in self.rc), key=lambda d: -d.conf)
        if not rob:
            return list(detections)
        keep = []
        for d in rob:
            c = obb_center(d.poly)
            hot = len(self.D) and (np.linalg.norm(self.D - c, axis=1) < self.rad).sum() >= self.n_min
            if hot and not (self.last is not None and np.linalg.norm(c - self.last) < self.near):
                continue
            keep.append(d)
        if keep:
            self.last = obb_center(keep[0].poly)
        if len(rob) >= 2:
            c0 = obb_center(rob[0].poly)
            add = [obb_center(d.poly)[None] for d in rob[1:] if np.linalg.norm(obb_center(d.poly) - c0) > self.sep]
            if add:
                self.D = np.vstack([self.D] + add)
        return keep + [d for d in detections if d.cls not in self.rc]


class JumpGate:
    def __init__(self, vmax=22.0, size=(0.5, 2.0), n_re=5):
        """vmax: px per frame (22 px at 30 fps, 1280x720 in our recordings: 99.9th percentile of real robot speed)."""
        self.vmax, self.size, self.n_re = vmax, size, n_re
        self.acc = None; self.Ls: list[float] = []; self.rej: list = []

    def accept(self, frame: int, o: Observation) -> bool:
        c = np.asarray(o.center, float); L = obb_length(o.poly)
        if self.acc is None:
            self.acc = (frame, c); self.Ls.append(L); return True
        Lref = float(np.median(self.Ls[-15:])); gap = frame - self.acc[0]
        ok = np.linalg.norm(c - self.acc[1]) <= self.vmax * gap + 0.15 * Lref and self.size[0] <= L / Lref <= self.size[1]
        if not ok:
            if self.rej and (frame - self.rej[-1][0] > 2
                             or np.linalg.norm(c - self.rej[-1][1]) > self.vmax * (frame - self.rej[-1][0]) + 0.15 * L
                             or not self.size[0] <= L / self.rej[-1][2] <= self.size[1]):
                self.rej = []
            self.rej.append((frame, c, L))
            if len(self.rej) < self.n_re:
                return False
            self.rej = []; self.Ls = [L]
        self.acc = (frame, c); self.Ls.append(L)
        return True


class DetectionGate:
    """detections of a frame -> gated `Observation` or None. Call once per frame, in order, with a frame counter."""

    def __init__(self, robot_classes=DEFAULT_ROBOT_CLASSES, front_classes=DEFAULT_FRONT_CLASSES, vmax=22.0, **distractor_kw):
        self.rc, self.fc = robot_classes, front_classes
        self.dm = DistractorMap(robot_classes=robot_classes, **distractor_kw); self.jg = JumpGate(vmax=vmax)

    def __call__(self, frame: int, detections) -> Observation | None:
        o = associate(self.dm.filter(detections), self.rc, self.fc)
        if o is None or not self.jg.accept(frame, o):
            return None
        return o
