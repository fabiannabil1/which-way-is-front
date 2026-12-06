"""Neural HMM (paper 4): the two-hypothesis decoder as a trainable linear-chain CRF layer. Requires PyTorch.

The costs of `hmm.TwoHypothesisHMM` (sigma, flip cost kappa, front weight w_f, motion weight w_m) become learnable and
the model is trained with the CRF negative log-likelihood (forward algorithm; frames without a label are marginalized).
Inference stays fixed-lag Viterbi. An optional visual network can add a unary term (`alpha * z`).

What we found (paper 4): training only helps if the training sequences contain ambiguous frames. Train on sequences
in which the front part is missing in bursts (`burst_dropout=True`) and in which the robot also reverses; with the motion
evidence oriented by the wheel command (`command_motion=True`) this was the best decoder we tested.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from .geometry import angle_dist
from .hmm import CommandSign


def features(observations, cmd_signs=None, k=3, v_min=0.05):
    """Per-sequence features from one observation (or None) per frame.

    Returns dict with hyps (T x 2 candidate headings), ff (front disagreement x conf), fm (motion disagreement),
    dpair (T x 2 x 2 angle changes between hypotheses of t-1 and t), valid (T, a hypothesis exists).
    With cmd_signs, the motion term is oriented by the command sign (reversing) and dropped when the sign is 0.
    """
    T = len(observations); hyps = np.full((T, 2), np.nan); last = None
    for f, o in enumerate(observations):
        ax = o.axis if o is not None else last
        if ax is None:
            continue
        last = ax; hyps[f] = [ax % (2 * math.pi), (ax + math.pi) % (2 * math.pi)]
    valid = ~np.isnan(hyps[:, 0])
    ff = np.zeros((T, 2)); fm = np.zeros((T, 2)); dpair = np.zeros((T, 2, 2))
    for f, o in enumerate(observations):
        if not valid[f]:
            continue
        h = hyps[f]
        if o is not None:
            b0 = o.front_heading
            if b0 is not None:
                ff[f] = max(o.front_conf, 0.05) * (angle_dist(h, b0) > math.pi / 2)
            j = f - k
            if j >= 0 and observations[j] is not None and o.length > 0:
                dv = np.asarray(o.center, float) - np.asarray(observations[j].center, float)
                sg = 1.0 if cmd_signs is None else cmd_signs[f]
                if sg != 0 and np.linalg.norm(dv) / k / o.length >= v_min:
                    fm[f] = angle_dist(h, math.atan2(dv[1], dv[0]) + (0.0 if sg > 0 else math.pi)) > math.pi / 2
        if f > 0 and valid[f - 1]:
            dpair[f] = angle_dist(hyps[f - 1][:, None], h[None, :])
    return dict(hyps=hyps, ff=ff, fm=fm, dpair=dpair, valid=valid)


def gold_states(hyps, gt):
    """State labels from ground-truth headings (rad, NaN = unlabelled): 0 = axis, 1 = axis + pi, -1 = no label."""
    y = np.full(len(gt), -1, np.int64); m = ~np.isnan(gt) & ~np.isnan(hyps[:, 0])
    y[m] = (angle_dist(hyps[m, 0], gt[m]) > math.pi / 2).astype(np.int64)
    return y


class NeuralHMM(nn.Module):
    def __init__(self, visual: nn.Module | None = None, sigma_deg=30.0, flip_cost=6.0, w_front=4.0, w_motion=1.0):
        super().__init__()
        self.visual = visual
        self.log_sigma = nn.Parameter(torch.tensor(math.log(math.radians(sigma_deg))))
        self.log_kappa = nn.Parameter(torch.tensor(math.log(flip_cost)))
        self.log_wf = nn.Parameter(torch.tensor(math.log(w_front)))
        self.log_wm = nn.Parameter(torch.tensor(math.log(w_motion)))
        self.alpha = nn.Parameter(torch.tensor(0.0))  # weight of the visual term; starts at 0 (= plain HMM)

    def params(self) -> dict:
        """Learned costs, usable as (approximate) parameters of `hmm.TwoHypothesisHMM` (which uses a hard min)."""
        return dict(sigma_deg=math.degrees(self.log_sigma.exp().item()), flip_cost=self.log_kappa.exp().item(),
                    w_front=self.log_wf.exp().item(), w_motion=self.log_wm.exp().item())

    def potentials(self, ff, fm, dpair, z=None):
        """Scores (higher = better). ff, fm: B x T x 2; dpair: B x T x 2 x 2; z: B x T visual score or None."""
        U = -self.log_wf.exp() * ff - self.log_wm.exp() * fm
        if z is not None:
            U = U + self.alpha * z[..., None] * torch.tensor([1.0, -1.0], device=ff.device)
        cost = dpair ** 2 / (2 * self.log_sigma.exp() ** 2); kap = self.log_kappa.exp()
        soft = -torch.logaddexp(-cost * 4, -kap * 4 * torch.ones_like(cost)) / 4   # smooth min(cost, kappa)
        return U, -soft

    @staticmethod
    def logz(U, P, valid, y=None):
        """Forward algorithm in log space; with labels y (-1 = free) the partition is restricted to them."""
        NEG = -1e4
        if y is not None:
            allow = torch.ones_like(U, dtype=torch.bool); lab = y >= 0
            allow[lab] = torch.nn.functional.one_hot(y[lab].clamp(min=0), 2).bool()
            U = U.masked_fill(~allow, NEG)
        a = U[:, 0]
        for t in range(1, U.shape[1]):
            step = torch.logsumexp(a[:, :, None] + P[:, t], 1) + U[:, t]
            a = torch.where(valid[:, t][:, None], step, a)
        return torch.logsumexp(a, -1)

    def nll(self, batch):
        U, P = self.potentials(batch["ff"], batch["fm"], batch["dpair"], batch.get("z"))
        return (self.logz(U, P, batch["valid"]) - self.logz(U, P, batch["valid"], batch["y"])).mean()

    def decode(self, feats, lag=3, z=None) -> np.ndarray:
        """Heading per frame (rad, NaN where no hypothesis) with fixed-lag Viterbi."""
        t = _tensors(feats)
        with torch.no_grad():
            U, P = self.potentials(t["ff"][None], t["fm"][None], t["dpair"][None], None if z is None else torch.as_tensor(z)[None])
        st = viterbi_lag(U[0].numpy(), P[0].numpy(), feats["valid"], lag)
        h = np.full(len(st), np.nan); m = st >= 0
        h[m] = feats["hyps"][np.where(m)[0], st[m]]
        return h


def viterbi_lag(U, P, valid, lag=3):
    """U: T x 2, P: T x 2 x 2 scores. The decision for frame t - lag is taken at frame t."""
    T = len(U); out = np.full(T, -1); bp = np.zeros((T, 2), np.int64); cost = None
    for f in range(T):
        if not valid[f]:
            continue
        if cost is None:
            cost = U[f].copy(); bp[f] = [0, 1]
        else:
            tot = cost[:, None] + P[f]; bp[f] = tot.argmax(0); cost = tot.max(0) + U[f]
        cost = cost - cost.max()
        s = int(cost.argmax()); g = f
        for _ in range(lag):
            if g <= 0 or not valid[g - 1]:
                break
            s = int(bp[g][s]); g -= 1
        out[g] = s
    if lag > 0 and cost is not None:
        s = int(cost.argmax()); g = T - 1
        while g >= 0 and not valid[g]:
            g -= 1
        for _ in range(lag + 1):
            if g < 0:
                break
            out[g] = s
            if g == 0 or not valid[g - 1]:
                break
            s = int(bp[g][s]); g -= 1
    return out


def _tensors(feats, y=None, sl=slice(None)):
    g = lambda a, dt=torch.float32: torch.as_tensor(np.ascontiguousarray(a[sl]), dtype=dt)
    out = dict(ff=g(feats["ff"]), fm=g(feats["fm"]), dpair=g(feats["dpair"]), valid=g(feats["valid"], torch.bool))
    if y is not None:
        out["y"] = g(y, torch.long)
    return out


def burst_mask(T, p, rng):
    """Frame indices removed in bursts of 10-60 frames until a fraction p of T is covered."""
    out = set()
    while len(out) < p * T:
        a = int(rng.integers(0, T)); out.update(range(a, min(T, a + int(rng.integers(10, 61)))))
    return out


def train(sequences, steps=1500, clip=64, batch=16, lr=3e-3, burst_dropout=True, seed=0, val=None, log_every=100):
    """sequences: list of (feats, gt) with feats from `features()` and gt headings (rad, NaN = unlabelled).

    The front evidence is removed during training: in bursts covering 20-80% of each clip (burst_dropout=True, the
    recipe that worked on new data) or at random with p = 0.3 per frame (the original recipe). Returns the model with
    the best validation NLL if `val` (list of (feats, gt)) is given, else the final model.
    """
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    data = [(f, gold_states(f["hyps"], g)) for f, g in sequences if len(g) >= clip]
    vdata = [(f, gold_states(f["hyps"], g)) for f, g in (val or [])]
    model = NeuralHMM(); opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    w = np.array([len(y) for _, y in data], float); w /= w.sum(); best, state = 1e18, None
    for step in range(steps):
        model.train(); B = []
        for k in rng.choice(len(data), batch, p=w):
            f, y = data[k]; st = int(rng.integers(0, len(y) - clip + 1)); B.append(_tensors(f, y, slice(st, st + clip)))
        X = {k: torch.stack([b[k] for b in B]) for k in B[0]}
        if burst_dropout:
            drop = torch.zeros(X["ff"].shape[:2], dtype=torch.bool)
            for b in range(batch):
                for i in burst_mask(clip, rng.uniform(0.2, 0.8), rng):
                    drop[b, i] = True
        else:
            drop = torch.rand(X["ff"].shape[:2]) < 0.3
        X["ff"] = X["ff"].masked_fill(drop[..., None], 0.0)
        loss = model.nll(X) / clip
        opt.zero_grad(); loss.backward(); opt.step()
        if vdata and (step + 1) % log_every == 0:
            model.eval()
            with torch.no_grad():
                v = sum(float(model.nll({k: x[None] for k, x in _tensors(f, y).items()})) for f, y in vdata)
            if v < best:
                best, state = v, {k: x.detach().clone() for k, x in model.state_dict().items()}
    if state is not None:
        model.load_state_dict(state)
    model.eval(); return model


def command_signs(commands, window=5):
    """Stable command signs for a list of (left, right) wheel commands (see hmm.CommandSign)."""
    cs = CommandSign(window)
    return np.array([cs.update(l, r) for l, r in commands])
