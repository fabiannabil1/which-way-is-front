"""Live or offline: two-class YOLO-OBB detector (robot + front part) -> gate -> HOLD and causal HMM -> overlay.

    pip install ultralytics opencv-python
    python examples/run_video.py --weights weights/robot_obb_2class.pt --source 0            # webcam
    python examples/run_video.py --weights weights/robot_obb_2class.pt --source video.mp4 --out out.mp4

With wheel commands (CSV with columns t, cmd_left, cmd_right; t in seconds from the start of the video) and an
omega table fitted for your robot, HOLD+omega is drawn as well:
    ... --commands commands.csv --omega examples/data/omega_table.json

The bundled weights were trained on 155 images of one robot under one camera; train your own two-class OBB model
(classes 'robot' and 'front') for a different robot.
"""
import argparse
import csv
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import heading360 as h3  # noqa: E402


def arrow(img, c, h, color, length=90, label=None):
    e = (int(c[0] + length * math.cos(h)), int(c[1] + length * math.sin(h)))
    cv2.arrowedLine(img, (int(c[0]), int(c[1])), e, color, 3, cv2.LINE_AA, tipLength=0.25)
    if label: cv2.putText(img, label, (e[0] + 4, e[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True); ap.add_argument("--source", default="0")
    ap.add_argument("--out", default=""); ap.add_argument("--show", action="store_true")
    ap.add_argument("--conf", type=float, default=0.25); ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--commands", default=""); ap.add_argument("--omega", default="")
    ap.add_argument("--max-frames", type=int, default=0)
    a = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(a.weights)
    src = int(a.source) if a.source.isdigit() else a.source
    cmds = [(float(r["t"]), float(r["cmd_left"]), float(r["cmd_right"])) for r in csv.DictReader(open(a.commands))] if a.commands else None
    gate, hold, hmm = h3.DetectionGate(), h3.Hold(), h3.TwoHypothesisHMM(**h3.DEFAULT_PARAMS, lag=0)
    hw = h3.HoldOmega(h3.OmegaTable.load(a.omega)) if (cmds and a.omega) else None
    writer = None; fps = 30.0
    for f, r in enumerate(model.predict(source=src, stream=True, conf=a.conf, imgsz=a.imgsz, verbose=False)):
        if a.max_frames and f >= a.max_frames: break
        t = f / fps
        o = gate(f, h3.from_ultralytics(r))
        hd = hold.update(o); hm = hmm.step(o); hm = None if hm is None else hm[1]
        hh = None
        if hw is not None:  # update every frame, also while the robot is not seen
            l, rr = next(((x[1], x[2]) for x in reversed(cmds) if x[0] <= t), (0, 0))
            hh = hw.update(o, t, (l, rr))
        img = r.orig_img.copy()
        if o is not None:
            cv2.polylines(img, [o.poly.astype(np.int32)], True, (255, 200, 0), 2, cv2.LINE_AA)
            if o.front_xy is not None: cv2.circle(img, tuple(int(v) for v in o.front_xy), 8, (0, 255, 255), 2)  # front part: yellow ring
        c = None if o is None else o.center
        if c is None and hold.h is not None and gate.jg.acc is not None: c = gate.jg.acc[1]  # last accepted position
        if c is not None:
            if hd is not None: arrow(img, c, hd, (0, 255, 0), 110, "HOLD")
            if hm is not None: arrow(img, c, hm, (255, 0, 255), 80, "HMM")
            if hh is not None: arrow(img, c, hh, (0, 200, 255), 140, "HOLD+w")
        if o is None: cv2.putText(img, "robot not detected", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
        if a.out:
            if writer is None:
                writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (img.shape[1], img.shape[0]))
            writer.write(img)
        if a.show:
            cv2.imshow("heading360", img)
            if cv2.waitKey(1) == 27: break
    if writer is not None: writer.release()


if __name__ == "__main__":
    main()
