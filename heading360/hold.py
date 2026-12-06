"""HOLD and HOLD+omega (paper 5): the simplest estimators that worked best on unseen recordings.

* `Hold`: use the front part when it is detected; otherwise keep the last heading, snapped to the end of the current
  box axis closest to it. Wrong on 0.12% of marker-labelled frames in our tests; fails only when the robot turns by
  90 degrees or more while it is not seen.
* `HoldOmega`: like `Hold`, but in every frame the held heading is first propagated by the angular velocity implied by
  the wheel command (dead reckoning from a learned `OmegaTable`), so it keeps turning while the robot is hidden.
"""
from __future__ import annotations

import json
import math

import numpy as np

from .geometry import TAU, angle_dist, wrap_pi
from .observation import Observation


class Hold:
    def __init__(self):
        self.h: float | None = None

    def update(self, obs: Observation | None) -> float | None:
        if obs is not None:
            b0 = obs.front_heading
            if b0 is not None:
                self.h = b0
            elif self.h is not None:
                a = obs.axis
                self.h = a if angle_dist(a, self.h) <= math.pi / 2 else (a + math.pi) % TAU
        return self.h


class OmegaTable:
    """Angular velocity (rad/s, image coordinates) per wheel command pair (left, right): median of the measured turn rate.

    Unknown pairs use the nearest known pair. Fit it from recordings of your own robot with `fit()`; the commands are
    delayed by `delay_frames` because the robot needs time to respond (6 frames = 0.2 s at 30 fps for ours).
    """

    def __init__(self, table: dict | None = None):
        self.table = {(float(l), float(r)): float(w) for (l, r), w in (table or {}).items()}

    def __call__(self, left, right) -> float:
        if left == 0 and right == 0:
            return 0.0
        k = (float(left), float(right))
        if k in self.table:
            return self.table[k]
        if not self.table:
            return 0.0
        near = min(self.table, key=lambda q: (q[0] - left) ** 2 + (q[1] - right) ** 2)
        return self.table[near]

    @staticmethod
    def samples(axis, left, right, fps=30.0, delay_frames=6, win=4, gap=5, max_jump_deg=45.0):
        """(left, right, omega) samples from one recording. axis: long box axis per frame (mod pi, NaN if not seen)."""
        u, cid = axis_chain(axis, gap, max_jump_deg)
        uu = u.copy()
        for c in np.unique(cid[cid >= 0]):
            m = cid == c; uu[m] = np.unwrap(u[m])
        T = len(left); out = []
        for t in range(win // 2, T - win // 2):
            a, b = t - win // 2, t + win // 2
            if cid[a] < 0 or cid[a] != cid[b] or np.isnan(uu[a]) or np.isnan(uu[b]) or t - delay_frames < 0:
                continue
            out.append((left[t - delay_frames], right[t - delay_frames], (uu[b] - uu[a]) * fps / win))
        return out

    @classmethod
    def fit(cls, samples, min_n=20) -> "OmegaTable":
        by: dict = {}
        for l, r, w in samples:
            by.setdefault((float(l), float(r)), []).append(w)
        return cls({k: float(np.median(v)) for k, v in by.items() if len(v) >= min_n})

    def save(self, path):
        json.dump([[l, r, w] for (l, r), w in sorted(self.table.items())], open(path, "w"), indent=0)

    @classmethod
    def load(cls, path) -> "OmegaTable":
        return cls({(l, r): w for l, r, w in json.load(open(path))})


def axis_chain(axis, gap=5, max_jump_deg=45.0):
    """Unwrap a mod-pi axis sequence into a continuous direction u (u[t] in {axis, axis+pi} closest to u[t-1]).
    A new chain starts after more than `gap` frames without a detection or an axis jump above `max_jump_deg`."""
    T = len(axis); u = np.full(T, np.nan); cid = np.full(T, -1); c = -1; last = None; lastf = -999
    for t in range(T):
        a = axis[t]
        if np.isnan(a):
            continue
        if last is None or t - lastf > gap:
            c += 1; v = a
        else:
            v = a if abs(wrap_pi(a - last)) <= math.pi / 2 else a + math.pi
            if abs(wrap_pi(v - last)) > math.radians(max_jump_deg):
                c += 1
        u[t] = wrap_pi(v); cid[t] = c; last = u[t]; lastf = t
    return u, cid


class HoldOmega:
    """HOLD propagated by the commanded turn rate. Call `update` every frame (also when the robot is not seen).

    The command applied `delay_frames` calls ago is used (or, if `delay_s` is given, the latest command at least
    `delay_s` seconds old, for variable frame rates).
    """

    def __init__(self, table: OmegaTable, delay_frames: int = 6, delay_s: float | None = None):
        self.table, self.delay_frames, self.delay_s = table, delay_frames, delay_s
        self.h: float | None = None; self.t: float | None = None; self.cmds: list = []

    def _command(self, t):
        if self.delay_s is None:
            j = len(self.cmds) - 1 - self.delay_frames
            return self.cmds[j][1:] if j >= 0 else None
        c = None
        for tt, l, r in self.cmds:
            if tt <= t - self.delay_s:
                c = (l, r)
            else:
                break
        return c

    def update(self, obs: Observation | None, t: float, command) -> float | None:
        """command: (left, right) wheel command sent at time t."""
        self.cmds.append((t, float(command[0]), float(command[1])))
        if self.delay_s is not None:
            self.cmds = [x for x in self.cmds if x[0] >= t - self.delay_s - 2.0]
        elif len(self.cmds) > self.delay_frames + 1:
            self.cmds.pop(0)
        if self.h is not None and self.t is not None:
            c = self._command(t)
            if c is not None:
                self.h += self.table(*c) * (t - self.t)
        if obs is not None:
            b0 = obs.front_heading
            if b0 is not None:
                self.h = b0
            elif self.h is not None:
                a = obs.axis
                self.h = a if angle_dist(a, self.h) <= math.pi / 2 else a + math.pi
        if self.h is not None:
            self.h = float(wrap_pi(self.h))
        self.t = t
        return self.h
