"""Behavioural tests on synthetic sequences (NumPy only). Run: python -m pytest tests"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import heading360 as h3  # noqa: E402


def robot(cx, cy, heading, front=True, L=60.0, W=40.0, conf=0.9):
    """Detections of a robot at (cx, cy) facing `heading`; the front part is a small box at the front end."""
    u = np.array([math.cos(heading), math.sin(heading)]); v = np.array([-u[1], u[0]]); c = np.array([cx, cy])
    poly = np.array([c + L / 2 * u + W / 2 * v, c - L / 2 * u + W / 2 * v, c - L / 2 * u - W / 2 * v, c + L / 2 * u - W / 2 * v])
    dets = [h3.Detection("robot", conf, poly)]
    if front:
        f = c + 0.38 * L * u
        dets.append(h3.Detection("front", 0.8, np.array([f + 5 * u + 10 * v, f - 5 * u + 10 * v, f - 5 * u - 10 * v, f + 5 * u - 10 * v])))
    return dets


def err(a, b):
    return math.degrees(float(h3.angle_dist(a, b)))


def test_front_heading_and_axis():
    for hd in np.radians([0, 30, 100, 190, 300]):
        o = h3.associate(robot(100, 100, hd))
        assert err(o.front_heading, hd) < 1e-6
        assert err(o.axis, hd % math.pi) < 1e-6 or err(o.axis + math.pi, hd) < 1e-6


def test_hold_keeps_heading_without_front():
    hold = h3.Hold(); hd = math.radians(40)
    hold.update(h3.associate(robot(0, 0, hd)))
    for k in range(50):  # front part missing, robot turns slowly: HOLD follows the axis
        out = hold.update(h3.associate(robot(0, 0, hd + math.radians(k), front=False)))
    assert err(out, hd + math.radians(49)) < 1e-6


def test_hmm_command_sign_fixes_reversing():
    """Robot reverses with the front part missing: forward-motion HMM flips, control-aware HMM does not."""
    hd = 0.0; obs, signs = [], []
    for f in range(60):
        x = 300 - 3.0 * f  # moving towards -x while facing +x: reversing
        obs.append(h3.associate(robot(x, 200, hd, front=(f < 5))))
        signs.append(-1.0)
    plain = h3.TwoHypothesisHMM(**h3.DEFAULT_PARAMS, lag=3).decode(obs)
    aware = h3.TwoHypothesisHMM(**h3.DEFAULT_PARAMS, lag=3).decode(obs, signs)
    assert err(plain[-1], hd) > 90
    assert max(err(h, hd) for h in aware) < 1e-6


def test_hmm_streaming_equals_offline():
    rng = np.random.default_rng(0); obs = []
    for f in range(200):
        obs.append(None if rng.random() < 0.1 else h3.associate(robot(200 + f, 200, 0.03 * f, front=rng.random() < 0.5)))
    for lag in (0, 3, 10):
        off = h3.TwoHypothesisHMM(lag=lag).decode(obs)
        m = h3.TwoHypothesisHMM(lag=lag); live = np.full(len(obs), np.nan)
        for o in obs:
            r = m.step(o)
            if r: live[r[0]] = r[1]
        for g, h in m.finish():
            live[g] = h
        assert np.allclose(off, live, equal_nan=True)


def test_hold_omega_turns_while_hidden():
    table = h3.OmegaTable({(-100, 100): -math.pi / 2})  # spinning left at 90 deg/s (image y down)
    hw = h3.HoldOmega(table, delay_frames=0); hold = h3.Hold(); hd = 0.0; dt = 1 / 30
    for f in range(31):  # 1 s hidden while spinning
        o = h3.associate(robot(0, 0, hd)) if f == 0 else None
        a = hw.update(o, f * dt, (-100, 100)); b = hold.update(o)
    assert err(a, -math.pi / 2) < 3.5
    assert err(b, 0.0) < 1e-6


def test_command_sign_window():
    cs = h3.CommandSign(window=2)
    assert [cs.update(100, 100) for _ in range(4)] == [0, 0, 1, 1]
    assert cs.update(-100, 100) == 0


def test_gate_rejects_jump_and_distractor():
    g = h3.DetectionGate()
    assert g(0, robot(100, 100, 0)) is not None
    assert g(1, robot(900, 600, 0)) is None          # implausible jump
    assert g(2, robot(103, 100, 0)) is not None
    for f in range(3, 20):                            # a static look-alike far away, seen next to the robot
        g(f, robot(100 + f, 100, 0) + robot(1200, 50, 0, front=False, conf=0.5))
    hidden = g(20, robot(1200, 50, 0, front=False, conf=0.95))
    assert hidden is None
