"""heading360: temporally consistent 360-degree heading for robots tracked by a lightweight oriented detector.

Core (NumPy only):
  Detection, Observation, associate, from_ultralytics   detections -> one robot observation per frame
  DetectionGate                                        label-free gate against false robot detections (paper 5)
  Hold, HoldOmega, OmegaTable                          HOLD and command-propagated HOLD (paper 5)
  TwoHypothesisHMM, CommandSign, command_sign          two-hypothesis HMM (paper 1), control-aware (paper 2)
Optional (PyTorch): heading360.neural_hmm (paper 4), heading360.fusion (paper 5, F1).
Self-training labels: heading360.selftrain (paper 3).
"""
from .gate import DetectionGate, DistractorMap, JumpGate
from .geometry import angle_dist, heading_from_front, obb_axis, obb_center, obb_length, wrap_2pi, wrap_pi
from .hmm import DEFAULT_PARAMS, CommandSign, TwoHypothesisHMM, command_sign
from .hold import Hold, HoldOmega, OmegaTable, axis_chain
from .observation import Detection, Observation, associate, from_ultralytics, read_detections_csv

__version__ = "0.1.0"
__all__ = ["Detection", "Observation", "associate", "from_ultralytics", "read_detections_csv", "DetectionGate",
           "DistractorMap", "JumpGate", "Hold", "HoldOmega", "OmegaTable", "axis_chain", "TwoHypothesisHMM",
           "CommandSign", "command_sign", "DEFAULT_PARAMS", "angle_dist", "heading_from_front", "obb_axis",
           "obb_center", "obb_length", "wrap_2pi", "wrap_pi"]
