# robot_obb_2class.pt

YOLO11n-OBB, two classes: `robot` (0) and `depan` (1, Indonesian for "front"). Trained with Ultralytics 8.4.67 on 155
hand-labelled images of one small differential-drive robot under one overhead camera (1280x720). It will not work on
other robots or cameras without retraining; use it to try `examples/run_video.py` on similar footage.

Note on the papers: about 110 of the 155 training images come from the two recordings used in papers 1, 3 (pilot) and 4
(original data), so results on those recordings are not tests on unseen video for the detector. The new recordings of
papers 2-5 were never used for training.

License: trained with Ultralytics YOLO, whose license (AGPL-3.0, https://ultralytics.com/license) applies to these
weights. Training metadata (local paths, optimizer state) has been removed.
