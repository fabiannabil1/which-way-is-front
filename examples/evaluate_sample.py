"""Run every estimator on the bundled sample session and compare with the fiducial-marker reference.

The sample is one recording of our differential-drive robot (5 409 frames at about 30 fps, the 'hard' command script:
fast spins, reversing) that the detector never saw in training: YOLO11n-OBB detections per frame, the wheel commands,
and the heading of an ArUco marker on the robot (not used by any estimator).

    python examples/evaluate_sample.py

Part 2 hides the robot (removes all detections) for 2 s at the start of every spin command, as if a person walked
between camera and robot, and counts windows in which the heading is still wrong after the robot reappears.
"""
import csv
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import heading360 as h3  # noqa: E402

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def load():
    dets = h3.read_detections_csv(f"{D}/sample_detections.csv")
    F = list(csv.DictReader(open(f"{D}/sample_frames.csv")))
    t = np.array([float(r["t"]) for r in F]); cmd = [(float(r["cmd_left"]), float(r["cmd_right"])) for r in F]
    gt = np.array([math.radians(float(r["gt_heading_deg"])) if r["gt_heading_deg"] else np.nan for r in F])
    return [dets.get(f, []) for f in range(len(F))], t, cmd, gt


def run_all(frames, t, cmd, table):
    """Every estimator, frame by frame (causal except the HMM's fixed lag). Returns {name: heading per frame}."""
    T = len(frames); out = {}
    gate = h3.DetectionGate()
    obs = [gate(f, frames[f]) for f in range(T)]
    out["B0 (front part per frame)"] = np.array([np.nan if o is None or o.front_heading is None else o.front_heading for o in obs])
    hold = h3.Hold(); out["HOLD"] = np.array([np.nan if (h := hold.update(o)) is None else h for o in obs])
    hw = h3.HoldOmega(table)
    out["HOLD+omega"] = np.array([np.nan if (h := hw.update(o, t[f], cmd[f])) is None else h for f, o in enumerate(obs)])
    out["HMM, lag 3"] = h3.TwoHypothesisHMM(**h3.DEFAULT_PARAMS, lag=3).decode(obs)
    cs = h3.CommandSign(5); signs = [cs.update(*c) for c in cmd]
    out["HMM + command sign, lag 3"] = h3.TwoHypothesisHMM(**h3.DEFAULT_PARAMS, lag=3).decode(obs, signs)
    return out


def wrong(h, gt, mask=None):
    m = ~np.isnan(gt) if mask is None else (~np.isnan(gt) & mask)
    e = np.degrees(np.abs(np.angle(np.exp(1j * (h - gt)))))
    return int((m & (np.isnan(h) | (e > 90))).sum()), int(m.sum())


def main():
    frames, t, cmd, gt = load(); table = h3.OmegaTable.load(f"{D}/omega_table.json")
    print(f"Sample: {len(frames)} frames, {int((~np.isnan(gt)).sum())} with marker reference.\n")
    print("1) As recorded: wrong frames (> 90 deg from the marker, or no output)")
    for name, h in run_all(frames, t, cmd, table).items():
        w, n = wrong(h, gt); print(f"   {name:28s} {w:5d} / {n}  ({100 * w / n:.2f}%)")

    spin = np.array([l == -r and l != 0 for l, r in cmd]); onsets = np.flatnonzero(spin[1:] & ~spin[:-1]) + 1
    hidden = np.zeros(len(frames), bool); windows = []
    for o in onsets:
        a, b = o, min(len(frames), o + int(round(2.0 / np.median(np.diff(t)))))
        if windows and a < windows[-1][2]: continue
        hidden[a:b] = True; windows.append((a, b, min(len(frames), b + 90)))
    occluded = [[] if hidden[f] else frames[f] for f in range(len(frames))]
    print(f"\n2) Robot hidden for 2 s at {len(windows)} spin onsets: windows still wrong in the 3 s after it reappears")
    for name, h in run_all(occluded, t, cmd, table).items():
        if name.startswith("B0"): continue
        fail = sum(wrong(h, gt, np.isin(np.arange(len(frames)), np.arange(b, c)))[0] >= 5 for a, b, c in windows)
        print(f"   {name:28s} {fail:3d} / {len(windows)} windows")


if __name__ == "__main__":
    main()
