# Which way is front?

**Temporally consistent 360° heading for robots tracked by a lightweight oriented object detector.**

An overhead camera with an oriented-box (OBB) detector such as YOLO11n-OBB gives a robot's position and box axis,
but a box angle is only defined modulo 180°. The usual fix is a second class for the robot's *front part*, which fails
under motion blur or occlusion: the heading flips by 180° and the controller steers the wrong way.
This repository holds five draft papers on the problem and `heading360`, a small Python package with every method
from them, so they can be used on other robots.

![The problem: with motion blur the front part disappears and the box gives two candidate headings](docs/figures/fig_problem.png)

> Status: independent research, drafts (December 2026). One robot, one room, one camera; see the limitations below.

## Papers

| # | Paper | Method in `heading360` | Result in one line |
|---|---|---|---|
| 1 | [Two-Hypothesis Decoding for Temporally Consistent 360° Heading](papers/Paper%201%20-%20Two-Hypothesis%20Decoding%20for%20Temporally%20Consistent%20360-Degree%20Heading%20from%20Lightweight%20Oriented%20Object%20Detectors%20in%20Overhead-Camera%20Robot%20Localization.pdf) | `TwoHypothesisHMM` | fewer flips than continuity filters on synthetic blur; no gain on closed-loop logs |
| 2 | [Control-Aware Resolution of the 180° Heading Ambiguity](papers/Paper%202%20-%20Control-Aware%20Resolution%20of%20the%20180-Degree%20Heading%20Ambiguity%20for%20Robots%20Localized%20by%20Lightweight%20Oriented%20Detectors.pdf) | `TwoHypothesisHMM` + `CommandSign` | the wheel-command sign replaces the "moves forward" assumption; helps when the front part is often missing |
| 3 | [Can a Temporal Heading Decoder Supervise Its Own Detector?](papers/Paper%203%20-%20Can%20a%20Temporal%20Heading%20Decoder%20Supervise%20Its%20Own%20Detector%20-%20Self-Training%20the%20Front-Part%20Detector%20of%20an%20Overhead%20Robot%20Tracker.pdf) | `selftrain` | negative: fine-tuning helps through domain adaptation, not through the temporal labels |
| 4 | [When Does End-to-End Training Help a Two-Hypothesis Heading Decoder?](papers/Paper%204%20-%20When%20Does%20End-to-End%20Training%20Help%20a%20Two-Hypothesis%20Heading%20Decoder%20-%20A%20Neural%20HMM%20for%20360-Degree%20Heading.pdf) | `neural_hmm` | only with ambiguous training data; with wheel commands the best decoder we tested |
| 5 | [When Does a Robot Need Temporal Reasoning to Know Which Way It Faces?](papers/Paper%205%20-%20When%20Does%20a%20Robot%20Need%20Temporal%20Reasoning%20to%20Know%20Which%20Way%20It%20Faces%20-%20A%20Field%20Study%20of%20360-Degree%20Heading.pdf) | `Hold`, `HoldOmega`, `DetectionGate`, `fusion` | on unseen recordings a simple hold rule is enough; propagate it with the commanded turn rate during occlusions |

![How the methods of papers 1 to 4 fit around the detector](docs/figures/fig_methods.png)

Paper 5 adds no new block to this diagram: it tests the blocks, and two simpler rules (HOLD and HOLD+ω), on new recordings.

## Dataset

![The six groups of recordings](docs/figures/fig_dataset.png)

The field study (paper 5) uses 42 recordings made after the detector was trained, so none of their frames are in its
155 training images. Every frame has the wheel command sent at that moment. For 32 sessions an ArUco marker on the robot
gives a reference heading that no method sees. Only one session is bundled here (`examples/data/`), as detections,
commands and the marker heading; the raw frames are not in the repository.

| set | what happens | sessions | frames | marker-labelled frames |
|---|---|---|---|---|
| A | scripted drives: spins, reversing, fast turns | 7 | 24,222 | none |
| B | the same, with the marker on the robot | 3 | 13,528 | 12,946 |
| C | a sheet of paper held over the robot by hand | 3 | 7,129 | none (12 occlusions) |
| V | a virtual occluder drawn into the live input while the robot spins | 3 | 9,038 | 7,649 |
| N | closed loop: the estimator steers the robot to 6 targets | 8 | 31,113 | 30,863 |
| N | closed loop: boustrophedon coverage path | 18 | 27,106 | 27,106 |
| | total | 42 | 112,136 | 78,564 |

All recordings: one differential-drive robot, one room, one overhead camera, 1280 × 720 at 30 fps.

## Results

![Wrong frames and failed occlusion windows over all 32 marker-labelled sessions](docs/figures/fig_results.png)

On normal driving every temporal rule removes most of the per-frame errors, and HOLD is as good as the HMM with wheel
commands. The difference shows when the robot is hidden while it turns: HOLD keeps the old heading and, when the robot
reappears, snaps to the wrong end of the box. HOLD+ω turns the held heading with the commanded turn rate.

![HOLD and HOLD+ω through a 2 s occlusion during a spin](docs/figures/fig_occlusion.png)

The figures are made with `experiment/scripts/p5_field/repo_figures.py` in the research folder (not in this repository),
which runs this package on the 32 sessions.

## Which method should I use?

From the field study (paper 5), on recordings the detector never saw, checked against a fiducial marker on the robot:

* **Front part reliable, robot mostly visible:** `Hold`. Use the front part when detected; otherwise keep the last
  heading, snapped to the current box axis. Wrong on 0.11% of the 78,564 marker-labelled frames, no parameters.
* **Robot can be hidden while it turns** (people, arms, other robots): `HoldOmega` with an `OmegaTable` fitted on
  your robot's wheel commands, plus `DetectionGate` against look-alikes. HOLD fails when the robot turns by 90° or
  more while hidden; HOLD+ω does not, as long as the commands are within the range it was calibrated on.
* **Front part often missing and the robot reverses:** `TwoHypothesisHMM` with `CommandSign` (paper 2). Do not use
  the HMM *without* commands on a robot that reverses: it assumes forward motion and flips.
* **You have labelled sequences and want learned costs:** `neural_hmm.train` (paper 4), on sequences with the front
  part removed in bursts and with reversing; otherwise training learns nothing.

## Install

```bash
git clone https://github.com/fabiannabil1/which-way-is-front && cd which-way-is-front
pip install -e .            # NumPy only
pip install -e ".[torch]"   # + neural_hmm, fusion
pip install -e ".[yolo]"    # + examples/run_video.py
```

## Quick start

```python
import heading360 as h3

gate = h3.DetectionGate(robot_classes=("robot",), front_classes=("front",))
hold = h3.Hold()
hmm = h3.TwoHypothesisHMM(**h3.DEFAULT_PARAMS, lag=0)   # lag 0 = strictly causal
cmd_sign = h3.CommandSign(window=5)

for f, (frame, (left, right)) in enumerate(stream):     # your camera frames + wheel commands
    dets = h3.from_ultralytics(model(frame)[0])          # or build h3.Detection(cls, conf, poly4x2) yourself
    obs = gate(f, dets)                                   # Observation or None
    heading = hold.update(obs)                            # radians, image coordinates (y down)
    decided = hmm.step(obs, cmd_sign.update(left, right)) # (frame index, heading) or None
```

With commands and a turn-rate table:

```python
table = h3.OmegaTable.fit(h3.OmegaTable.samples(axis_per_frame, left, right, fps=30))  # from a recording without occlusion
hw = h3.HoldOmega(table, delay_frames=6)                  # robot response delay, 0.2 s at 30 fps for ours
heading = hw.update(obs, t, (left, right))                # call every frame, also when obs is None
```

## Examples

```bash
python examples/evaluate_sample.py          # all estimators on a bundled recording, against the marker reference
python examples/run_video.py --weights weights/robot_obb_2class.pt --source video.mp4 --out out.mp4
```

`examples/evaluate_sample.py` on the bundled session (5 409 frames, fast spins and reversing, never seen by the detector):

| method | wrong frames | windows still wrong after a 2 s occlusion during a spin |
|---|---|---|
| per-frame front part (B0) | 16.12% (mostly no front part) | – |
| HOLD | 0.09% | 3 / 19 |
| HOLD+ω | 0.09% | 1 / 19 |
| HMM, forward-motion assumption, lag 3 | 5.36% | 10 / 19 |
| HMM + command sign, lag 3 | 0.00% | 1 / 19 |

One session only; the papers report all sessions.

## What is in the repository

```
heading360/      the package
  observation.py   Detection, Observation, associate(), from_ultralytics()
  gate.py          DetectionGate = DistractorMap + JumpGate                          (paper 5)
  hold.py          Hold, HoldOmega, OmegaTable                                       (paper 5)
  hmm.py           TwoHypothesisHMM, CommandSign                                     (papers 1, 2)
  neural_hmm.py    NeuralHMM, features(), train()            [PyTorch]               (paper 4)
  fusion.py        Fusion GRU "F1", FusionLive, train()      [PyTorch]               (paper 5)
  selftrain.py     FrontTemplate, YOLO-OBB pseudo-labels                             (paper 3)
examples/        evaluate_sample.py, run_video.py, data/ (one recording: detections, wheel commands, marker heading)
weights/         YOLO11n-OBB, classes 'robot' and 'depan' (= front), trained on 155 images of our robot only
papers/          the five draft papers (PDF)
tests/           python -m pytest tests
```

The core estimators reproduce, frame for frame, the experiment code used for the papers (checked on 13 recordings,
including the gate, the command sign and the HMM at lags 0, 3 and 30).

## Data format

A detection is a class name, a confidence and the 4 corner points of the box in pixels. `read_detections_csv` reads
CSV files with columns `frame, cls, conf, x1, y1, x2, y2, x3, y3, x4, y4`. Headings are radians in image coordinates
(x right, y down). Wheel commands are whatever your robot uses (we used PWM values); only their sign (HMM) and the
learned turn rate per command pair (HOLD+ω) matter.

## Limitations

All results come from one differential-drive robot, one room and one overhead camera. Most occlusions were removed
or drawn into the images; only twelve were physical. HOLD+ω and the gate were designed after seeing simulated
occlusions (stated in paper 5). The bundled detector will not work on other robots: train a two-class OBB model on
your own images. The papers are drafts and have not been peer reviewed.

## License

Code and sample data: MIT. The detector weights in `weights/` were trained with Ultralytics YOLO and carry its
AGPL-3.0 license (see `weights/README.md`). The `heading360` package itself does not depend on Ultralytics.
If you use this, please cite the corresponding paper (drafts, PDF in `papers/`).
