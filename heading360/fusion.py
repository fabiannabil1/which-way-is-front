"""Learned fusion "F1" (paper 5): a small causal GRU from raw detections + wheel commands to a 360-degree heading.

Input per frame (the same information HOLD+omega and the gate use, without hand-made rules): the top K robot
candidates (present, conf, position, axis as (cos 2a, sin 2a), length), the best front part (present, conf, position,
offset to the top candidate in robot lengths), the left/right wheel command and the frame interval. Model: per-frame
MLP -> GRU -> unit vector (cos, sin). It has to learn which candidate is the robot, the turn rate per command, the
response delay and when to trust the front part. In paper 5 it matched HOLD+omega with the gate and lost that ability
when the wheel commands were withheld. Requires PyTorch.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from .geometry import obb_axis, obb_center, obb_length
from .observation import DEFAULT_FRONT_CLASSES, DEFAULT_ROBOT_CLASSES, _as_set

K = 3
D_CAND = 7
D = K * D_CAND + 6 + 3


def frame_features(detections, left, right, dt, image_size=(1280, 720), cmd_scale=300.0, len_scale=200.0,
                   robot_classes=DEFAULT_ROBOT_CLASSES, front_classes=DEFAULT_FRONT_CLASSES) -> np.ndarray:
    W, H = image_size; x = np.zeros(D, np.float32); rc, fc = _as_set(robot_classes), _as_set(front_classes)
    rob = sorted((d for d in detections if d.cls in rc), key=lambda d: -d.conf)[:K]
    for k, d in enumerate(rob):
        c = obb_center(d.poly); a = obb_axis(d.poly)
        x[k * D_CAND:(k + 1) * D_CAND] = [1, d.conf, c[0] / W * 2 - 1, c[1] / H * 2 - 1, math.cos(2 * a), math.sin(2 * a),
                                          obb_length(d.poly) / len_scale]
    dep = [d for d in detections if d.cls in fc]; o = K * D_CAND
    if dep:
        q = max(dep, key=lambda d: d.conf); p = obb_center(q.poly)
        x[o:o + 4] = [1, q.conf, p[0] / W * 2 - 1, p[1] / H * 2 - 1]
        if rob:
            x[o + 4:o + 6] = (p - obb_center(rob[0].poly)) / obb_length(rob[0].poly)
    x[o + 6:o + 9] = [left / cmd_scale, right / cmd_scale, dt * 30 - 1]
    return x


def sequence_features(frames, commands, times, **kw) -> np.ndarray:
    """frames: list of detection lists; commands: list of (left, right); times: seconds. -> T x D."""
    return np.stack([frame_features(dets, l, r, (times[f] - times[f - 1]) if f else 1 / 30, **kw)
                     for f, (dets, (l, r)) in enumerate(zip(frames, commands))])


class Fusion(nn.Module):
    def __init__(self, hid=96):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(D, hid), nn.ReLU(), nn.Linear(hid, hid), nn.ReLU())
        self.gru = nn.GRU(hid, hid, batch_first=True); self.out = nn.Linear(hid, 2)

    def forward(self, x, h=None):
        z, h = self.gru(self.inp(x), h); y = self.out(z)
        return y / (y.norm(dim=-1, keepdim=True) + 1e-6), h


def predict(model, X) -> np.ndarray:
    """Heading (rad) per frame, causal."""
    with torch.no_grad():
        y, _ = model(torch.from_numpy(X)[None])
    y = y[0].numpy(); return np.arctan2(y[:, 1], y[:, 0])


class FusionLive:
    """One frame per call; the GRU state is carried between calls."""

    def __init__(self, model: Fusion, **feature_kw):
        self.m = model.eval(); self.h = None; self.t = None; self.kw = feature_kw

    def update(self, detections, left, right, t) -> float:
        dt = (t - self.t) if self.t is not None else 1 / 30; self.t = t
        x = frame_features(detections, left, right, dt, **self.kw)
        with torch.no_grad():
            y, self.h = self.m(torch.from_numpy(x)[None, None], self.h)
        y = y[0, 0].numpy(); return math.atan2(y[1], y[0])


def mirror(X, Y, mx, my):
    """Mirror augmentation in x and/or y. One mirror reverses the turning direction, so left/right commands swap."""
    X = X.copy(); Y = Y.copy()
    for k in range(K):
        b = k * D_CAND
        if mx: X[:, b + 2] *= -1
        if my: X[:, b + 3] *= -1
        if mx != my: X[:, b + 5] *= -1
    o = K * D_CAND
    if mx: X[:, o + 2] *= -1; X[:, o + 4] *= -1
    if my: X[:, o + 3] *= -1; X[:, o + 5] *= -1
    if mx != my: X[:, [o + 6, o + 7]] = X[:, [o + 7, o + 6]]
    if mx: Y[:, 0] *= -1
    if my: Y[:, 1] *= -1
    return X, Y


def train(sequences, steps=4000, seq_len=300, batch=32, seed=0, log_every=500):
    """sequences: list of dict(X = T x D features, X_occluded = features of the same frames with the robot and front
    removed (only distractors left), gt = heading per frame in rad, NaN = unlabelled).

    Augmentation: random occlusions (0-4 per clip, 10-120 frames) that replace X by X_occluded, and mirroring.
    (Paper 5 additionally used detections on images with a rendered occluder.)
    """
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    m = Fusion(); opt = torch.optim.Adam(m.parameters(), 1e-3); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    w = np.array([len(s["gt"]) for s in sequences], float); w /= w.sum()

    def sample():
        s = sequences[rng.choice(len(sequences), p=w)]; T = len(s["gt"])
        a = int(rng.integers(0, max(1, T - seq_len))); b = min(T, a + seq_len); X = s["X"][a:b].copy()
        for _ in range(int(rng.integers(0, 5))):
            if b - a <= 10: break
            t = int(rng.integers(a, b - 10)); n = int(rng.integers(10, 121))
            X[t - a:min(b, t + n) - a] = s["X_occluded"][t:min(b, t + n)]
        g = s["gt"][a:b]; Y = np.nan_to_num(np.stack([np.cos(g), np.sin(g)], 1)).astype(np.float32); M = ~np.isnan(g)
        X, Y = mirror(X, Y, bool(rng.random() < 0.5), bool(rng.random() < 0.5))
        pad = seq_len - len(X)
        if pad:
            X = np.pad(X, ((0, pad), (0, 0))); Y = np.pad(Y, ((0, pad), (0, 0))); M = np.pad(M, (0, pad))
        return X, Y, M

    for it in range(steps):
        Bt = [sample() for _ in range(batch)]
        X, Y, M = (torch.from_numpy(np.stack([b[i] for b in Bt])) for i in range(3))
        y, _ = m(X); loss = ((1 - (y * Y).sum(-1)) * M).sum() / M.sum().clamp(min=1)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step()
        if log_every and it % log_every == 0:
            print(f"step {it} loss {loss.item():.4f}", flush=True)
    return m.eval()
