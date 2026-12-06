"""Regression test on the bundled sample session: the numbers printed by examples/evaluate_sample.py."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples"))
import evaluate_sample as ev  # noqa: E402
import heading360 as h3  # noqa: E402


def test_sample_numbers():
    frames, t, cmd, gt = ev.load()
    out = ev.run_all(frames, t, cmd, h3.OmegaTable.load(os.path.join(ev.D, "omega_table.json")))
    got = {k: ev.wrong(h, gt)[0] for k, h in out.items()}
    assert got == {"B0 (front part per frame)": 872, "HOLD": 5, "HOLD+omega": 5, "HMM, lag 3": 290, "HMM + command sign, lag 3": 0}
