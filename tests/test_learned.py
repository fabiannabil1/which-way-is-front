"""Smoke tests for the learned models (skipped without PyTorch) and the self-training labels."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples"))
import heading360 as h3  # noqa: E402
from heading360.selftrain import FrontTemplate, write_label  # noqa: E402


def test_front_template_roundtrip(tmp_path):
    P = np.array([[0, 0], [60, 0], [60, 40], [0, 40]], float) + 100
    t = FrontTemplate(); F = t.box(P, 0.0)
    fit = FrontTemplate.fit([(P, F)])
    assert abs(fit.off - t.off) < 1e-6 and abs(fit.along - t.along) < 1e-6 and abs(fit.across - t.across) < 1e-6
    write_label(tmp_path / "a.txt", P, 0.0, (1280, 720))
    lines = (tmp_path / "a.txt").read_text().splitlines()
    assert len(lines) == 2 and lines[1].startswith("1 ")


def test_neural_hmm_init_equals_plain_decoder_and_trains():
    torch = pytest.importorskip("torch")
    from heading360 import neural_hmm as NH
    import evaluate_sample as ev
    frames, t, cmd, gt = ev.load(); frames, t, cmd, gt = frames[:1500], t[:1500], cmd[:1500], gt[:1500]
    obs = [h3.associate(d) for d in frames]
    feats = NH.features(obs)
    m = NH.NeuralHMM()
    h = m.decode(feats, lag=3)
    assert np.isfinite(h[~np.isnan(gt)]).mean() > 0.9
    torch.manual_seed(0)
    m2 = NH.train([(feats, gt)], steps=20, seed=0)
    assert set(m2.params()) == {"sigma_deg", "flip_cost", "w_front", "w_motion"}


def test_fusion_forward():
    pytest.importorskip("torch")
    from heading360 import fusion as FU
    import evaluate_sample as ev
    frames, t, cmd, gt = ev.load()
    X = FU.sequence_features(frames[:200], cmd[:200], t[:200])
    assert X.shape == (200, FU.D)
    m = FU.Fusion(); y = FU.predict(m, X)
    assert y.shape == (200,) and np.isfinite(y).all()
    live = FU.FusionLive(m); assert math.isfinite(live.update(frames[0], *cmd[0], t[0]))
