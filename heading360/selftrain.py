"""Self-training labels for the front-part detector (paper 3).

Run a long-lag decoder offline on unlabelled video, turn each decided heading into a front-part box with a template
fitted on manual labels, and write YOLO-OBB label files to fine-tune the detector.

Honest summary of paper 3: fine-tuning on frames of the target camera removed almost all missing front parts, but
that came from domain adaptation; naive labels (the detector's own front part) did as well downstream. Labels from the
temporal decoder, and from the decoder with wheel commands, made the detector miss the front part less often but put
it on the wrong end more often; after temporal decoding no supervisor beat the deployed detector. Use this module to
adapt a detector to a new camera, not to expect better headings.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .geometry import obb_center


@dataclass
class FrontTemplate:
    """Front box relative to the robot box: center `off`*L ahead along the heading, size `along`*L x `across`*W
    (L, W = long and short side of the robot box). Defaults were fitted on our 155 manual labels."""
    off: float = 0.381
    along: float = 0.261
    across: float = 0.755

    def box(self, robot_poly, heading) -> np.ndarray:
        P = np.asarray(robot_poly, float).reshape(4, 2); c = P.mean(0); e = [P[1] - P[0], P[2] - P[1]]
        L = np.linalg.norm(max(e, key=np.linalg.norm)); W = np.linalg.norm(min(e, key=np.linalg.norm))
        ax = np.array([math.cos(heading), math.sin(heading)]); pp = np.array([-ax[1], ax[0]])
        fc = c + self.off * L * ax; a, b = self.along * L / 2, self.across * W / 2
        return np.array([fc + a * ax + b * pp, fc - a * ax + b * pp, fc - a * ax - b * pp, fc + a * ax - b * pp])

    @classmethod
    def fit(cls, pairs) -> "FrontTemplate":
        """pairs: list of (robot_poly, front_poly) from manual labels. Medians of the relative offset and size."""
        off, along, across = [], [], []
        for P, F in pairs:
            P = np.asarray(P, float).reshape(4, 2); F = np.asarray(F, float).reshape(4, 2)
            c = P.mean(0); v = obb_center(F) - c; e = [P[1] - P[0], P[2] - P[1]]
            Lv = max(e, key=np.linalg.norm); L = np.linalg.norm(Lv); W = np.linalg.norm(min(e, key=np.linalg.norm))
            u = Lv / L * np.sign(Lv @ v or 1.0); fe = [F[1] - F[0], F[2] - F[1]]
            fl = [abs(x @ u) for x in fe]; fw = [abs(x @ np.array([-u[1], u[0]])) for x in fe]
            off.append(v @ u / L); along.append(max(fl) / L); across.append(max(fw) / W)
        return cls(float(np.median(off)), float(np.median(along)), float(np.median(across)))


def yolo_obb_line(cls_id, poly, image_size) -> str:
    w, h = image_size; q = (np.asarray(poly, float).reshape(4, 2) / [w, h]).clip(0, 1).ravel()
    return f"{cls_id} " + " ".join(f"{v:.6f}" for v in q)


def write_label(path, robot_poly, heading, image_size, template: FrontTemplate | None = None, robot_id=0, front_id=1):
    """One YOLO-OBB label file with the robot box and the template front box for the given heading (rad)."""
    t = template or FrontTemplate()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(yolo_obb_line(robot_id, robot_poly, image_size) + "\n" +
                          yolo_obb_line(front_id, t.box(robot_poly, heading), image_size) + "\n")
