"""Two-hypothesis HMM over the box axis (paper 1) with optional wheel-command evidence (paper 2).

In each frame the heading is either the box axis (state 0) or the axis + pi (state 1). Costs (lower is better):
  transition : min(delta^2 / (2 sigma^2), flip_cost)   delta = change of the hypothesis angle between frames
  front part : w_front * conf  if the hypothesis disagrees (> 90 deg) with the per-frame front-part heading
  motion     : w_motion        if the hypothesis disagrees with the direction of motion (speed >= v_min robot lengths/frame,
                               measured over k frames)
Decoding is Viterbi with a fixed lag: the decision for frame t is taken at frame t + lag (lag 0 = strictly causal).
Without a robot detection the last axis is carried without evidence.

Control-aware (paper 2): pass `cmd_sign` per frame (+1 commanded straight forward, -1 straight backward, 0 unknown:
turning, spinning, stopped). The motion evidence then uses the direction of motion + pi when reversing and is ignored
when the sign is 0. Use `CommandSign` to obtain a sign that has been stable for a few frames (robot latency).
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from .geometry import TAU, angle_dist
from .observation import Observation

# Default ("a priori") parameters, not tuned on any data; used in papers 3 and 5.
DEFAULT_PARAMS = dict(sigma_deg=30.0, flip_cost=6.0, w_front=4.0, w_motion=1.0, v_min=0.05, k=3)


def command_sign(left, right, straight=0.3) -> float:
    """+1 / -1 when both wheels drive mostly in the same direction (|l + r| >= straight * (|l| + |r|)), else 0."""
    su, ab = left + right, abs(left) + abs(right)
    return float(np.sign(su)) if ab > 0 and abs(su) >= straight * ab else 0.0


class CommandSign:
    """Sign of the wheel command, used only after it has been constant for `window` + 1 frames (paper 2: window 5)."""

    def __init__(self, window=5):
        self.buf = deque(maxlen=window + 1)

    def update(self, left, right) -> float:
        self.buf.append(command_sign(left, right))
        s = self.buf[-1]
        return s if len(self.buf) == self.buf.maxlen and s != 0 and all(x == s for x in self.buf) else 0.0


class TwoHypothesisHMM:
    """Streaming decoder. Call `step()` once per frame (observation or None); it returns (frame, heading) for the
    frame decided now (frame = current - lag), or None. Call `finish()` at the end of a sequence for the last frames."""

    def __init__(self, sigma_deg=30.0, flip_cost=6.0, w_front=4.0, w_motion=1.0, v_min=0.05, k=3, lag=0):
        self.sig = math.radians(sigma_deg); self.flip_cost, self.w_front, self.w_motion = flip_cost, w_front, w_motion
        self.v_min, self.k, self.lag = v_min, k, lag
        self.f = -1; self.cost = np.zeros(2); self.prev = None; self.last_axis = None
        self.hist = deque(maxlen=lag + 1)       # (hyps or None, backpointers) of the last lag + 1 frames
        self.centers = deque(maxlen=k + 1)      # (center or None, length) of the last k + 1 frames

    def step(self, obs: Observation | None, cmd_sign: float | None = None):
        self.f += 1
        self.centers.append((None if obs is None else np.asarray(obs.center, float), 0.0 if obs is None else obs.length))
        ax = obs.axis if obs is not None else self.last_axis
        if ax is None:
            self.hist.append((None, np.array([0, 1]))); return None
        self.last_axis = ax
        h = np.array([ax % TAU, (ax + math.pi) % TAU])
        if self.prev is None:
            new = np.zeros(2); bp = np.array([0, 1])
        else:
            d = angle_dist(h[None, :], self.prev[:, None])
            tot = self.cost[:, None] + np.minimum(d ** 2 / (2 * self.sig ** 2), self.flip_cost)
            bp = np.argmin(tot, 0); new = tot.min(0)
        e = np.zeros(2)
        if obs is not None:
            b0 = obs.front_heading
            if b0 is not None:
                e += self.w_front * max(obs.front_conf, 0.05) * (angle_dist(h, b0) > math.pi / 2)
            if len(self.centers) == self.k + 1 and self.centers[0][0] is not None and obs.length > 0:
                dv = np.asarray(obs.center, float) - self.centers[0][0]
                sg = 1.0 if cmd_sign is None else cmd_sign
                if np.linalg.norm(dv) / self.k / obs.length >= self.v_min and not np.isnan(sg) and sg != 0:
                    mv = math.atan2(dv[1], dv[0]) + (0.0 if sg > 0 else math.pi)
                    e += self.w_motion * (angle_dist(h, mv) > math.pi / 2)
        self.cost = new + e; self.cost -= self.cost.min(); self.prev = h
        self.hist.append((h, bp))
        s = int(np.argmin(self.cost)); i = len(self.hist) - 1
        for _ in range(self.lag):
            if i <= 0 or self.hist[i - 1][0] is None:
                break
            s = int(self.hist[i][1][s]); i -= 1
        return self.f - (len(self.hist) - 1 - i), float(self.hist[i][0][s])

    def finish(self):
        """Decisions for the last frames, from the best final path (only needed when lag > 0)."""
        out = []
        if self.lag == 0 or self.prev is None:
            return out
        s = int(np.argmin(self.cost)); i = len(self.hist) - 1
        while i >= 0 and self.hist[i][0] is None:
            i -= 1
        for _ in range(self.lag + 1):
            if i < 0:
                break
            out.append((self.f - (len(self.hist) - 1 - i), float(self.hist[i][0][s])))
            if i == 0 or self.hist[i - 1][0] is None:
                break
            s = int(self.hist[i][1][s]); i -= 1
        return out[::-1]

    def decode(self, observations, cmd_signs=None) -> np.ndarray:
        """Offline: one observation (or None) per frame -> heading per frame (NaN before the first detection)."""
        out = np.full(len(observations), np.nan)
        for f, o in enumerate(observations):
            r = self.step(o, None if cmd_signs is None else cmd_signs[f])
            if r is not None:
                out[r[0]] = r[1]
        for g, h in self.finish():
            out[g] = h
        return out
