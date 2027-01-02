"""Every frame of the second before a hit, as tokens: both players' bodies and the shuttle in 3D (after Birdseye's
broadcast student: attention inside a frame, then along each token's own track, alternating).

Tokens per frame: hitter arms and head, hitter legs and feet, opponent arms and head, opponent legs and feet, shuttle.
There is no racket track. Joints are relative to the feet in body heights (rallychain/flight/movement.py), feet and
shuttle in court metres, everything in the hitter's frame. Nothing after hit - cut is read. The shuttle comes from the
fitted flights: the one before the last hit as fitted between its two hits, the incoming one as fitted up to the
contact, or for an early forecast as refitted on the cut track (scripts/eval/cut_refit.py).
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .movement import CONF, JOINTS
from .seq import FLIGHT, G, VT, flight_vec

ARMS = [i for i, j in enumerate(JOINTS) if j[1:] in ("sho", "elb", "wri") or j == "nose"]
LEGS = [i for i in range(len(JOINTS)) if i not in ARMS]
N_TOK = 5


def _paths(F, n, dt=1 / 60):
    """Positions of flights F (N,6) every dt from the hit, n steps: (N, n, 3) sideways, depth past the net, height."""
    p, v = flight_vec(F); out = np.empty((len(F), n, 3), np.float32); g = np.array([0.0, 0.0, -G])
    acc = lambda w: g - G / VT ** 2 * np.linalg.norm(w, axis=1, keepdims=True) * w  # noqa: E731
    for i in range(n):
        out[:, i] = p; vm = v + 0.5 * dt * acc(v); p, v = p + dt * vm, v + dt * acc(vm)
    out[..., 2] = np.maximum(out[..., 2], 0)
    return out


def windows(x: pd.DataFrame, folder: str, cut, T=16, step=2, air=None):
    """x: seq.hits_table + label_rate. cut: seconds before each hit at which watching stops (number or one per hit).
    T frames, `step` label frames apart, the last at the cutoff. air (H, >=6): the incoming flight's launch refitted
    on the cut track, in the opponent's frame. Returns body (H, T, 2, 13, 2), feet (H, T, 2, 2), shuttle (H, T, 3)."""
    H = len(x); cut = np.broadcast_to(np.asarray(cut, float), H); off = np.arange(T)[::-1] * step
    body = np.full((H, T, 2, len(JOINTS), 2), np.nan, np.float32); feet = np.full((H, T, 2, 2), np.nan, np.float32)
    for m, g in x.groupby("match", sort=False):
        p = os.path.join(folder, f"{m}_movement.csv.gz")
        if not os.path.exists(p):
            continue
        cols = ["set", "rally", "label_frame"] + [f"{s}_{a}" for s in ("near", "far") for a in "xy"] + [f"{s}_{j}_{c}" for s in ("near", "far") for j in JOINTS for c in "uvc"]
        d = pd.read_csv(p, usecols=cols); key = (d.set.to_numpy() * 1000 + d.rally.to_numpy()) * 1e7 + d.label_frame.to_numpy(float)
        o = np.argsort(key, kind="stable"); key = key[o]; J, Q = [], []
        for s in ("near", "far"):
            q = d[[f"{s}_{j}_{c}" for j in JOINTS for c in "uvc"]].to_numpy(float)[o].reshape(len(d), -1, 3)
            uv = np.where(q[..., 2:] >= CONF, q[..., :2], np.nan)
            torso = np.linalg.norm(q[:, 1:3, :2].mean(1) - q[:, 7:9, :2].mean(1), axis=1)
            J.append((uv - q[:, 11:13, :2].mean(1, keepdims=True)) / (np.nanmedian(torso) / 0.3) * np.array([1.0, -1.0])); Q.append(d[[f"{s}_x", f"{s}_y"]].to_numpy(float)[o])
        J, Q = np.stack(J, 1), np.stack(Q, 1)                        # (frames, near/far, ...)
        r = g.index.to_numpy(); fps = g.fps.to_numpy(float); far = (g.side == "far").to_numpy(); sg = np.where(far, -1.0, 1.0)[:, None]
        end = (g.set.to_numpy() * 1000 + g.rally.to_numpy()) * 1e7 + g.frame.to_numpy(float) - np.round(cut[r] * fps) + 0.25
        want = end[:, None] - off[None]; i = np.searchsorted(key, want) - 1; ok = (i >= 0) & (want - key[np.maximum(i, 0)] < 3); i = np.maximum(i, 0)
        for a, own in enumerate((far.astype(int), 1 - far.astype(int))):
            b = J[i, own[:, None]]; f = Q[i, own[:, None]]
            b = b * np.stack([sg, np.ones_like(sg)], -1)[:, :, None]
            f = np.stack([sg * (f[..., 0] - 3.05), sg * (f[..., 1] - 6.7) * (1 if a == 0 else -1)], -1)
            body[r, :, a] = np.where(ok[..., None, None], b, np.nan); feet[r, :, a] = np.where(ok[..., None], f, np.nan)
    # shuttle: seconds since the last hit at each frame -> position on the flight in the air then
    n = 121; dt = 1 / 60; F = np.where(x.usable.to_numpy()[:, None], x[FLIGHT].to_numpy(float), np.nan); ok = np.isfinite(F).all(1)
    P = np.full((H, n, 3), np.nan, np.float32); P[ok] = _paths(F[ok], n)
    A = P if air is None else np.full_like(P, np.nan)
    if air is not None:
        ok = np.isfinite(air[:, :6]).all(1); A[ok] = _paths(air[ok, :6], n)        # row k = the flight coming to hit k
    rid = x.rally_id.to_numpy(); side = x.side.to_numpy(); fr = x.frame.to_numpy(float); fps = x.fps.to_numpy(float)
    sh = np.full((H, T, 3), np.nan, np.float32); now = fr[:, None] - np.round(cut * fps)[:, None] - off[None]; k = np.arange(H)
    for j in (1, 2):
        src = k - j; has = (src >= 0) & (rid[np.maximum(src, 0)] == rid); src = np.maximum(src, 0)
        s = (now - fr[src][:, None]) / fps[:, None]; inside = has[:, None] & (s >= 0)
        if j == 2:
            inside &= now < fr[k - 1][:, None]
        b = np.clip(np.round(np.nan_to_num(s) / dt).astype(int), 0, n - 1); Q = (A[k[:, None], b] if j == 1 and air is not None else P[src[:, None], b])
        same = (side[src] == side)[:, None]; f = np.where(same, 1.0, -1.0)
        q = np.stack([Q[..., 0] * f, Q[..., 1] * f, Q[..., 2]], -1)              # hitter's frame, + = past the net
        sh = np.where((inside & (s <= (n - 1) * dt))[..., None], q, sh)
    return body, feet, sh.astype(np.float32)


class Block(nn.Module):
    def __init__(self, d, heads, drop):
        super().__init__()
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.track = nn.MultiheadAttention(d, heads, drop, batch_first=True); self.frame = nn.MultiheadAttention(d, heads, drop, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d)); self.drop = nn.Dropout(drop)

    def forward(self, z):                                     # (B, T, K, d)
        B, T, K, d = z.shape
        q = self.n1(z).transpose(1, 2).reshape(B * K, T, d); z = z + self.drop(self.track(q, q, q, need_weights=False)[0]).reshape(B, K, T, d).transpose(1, 2)
        q = self.n2(z).reshape(B * T, K, d); z = z + self.drop(self.frame(q, q, q, need_weights=False)[0]).reshape(B, T, K, d)
        return z + self.drop(self.ff(self.n3(z)))


class FrameNet(nn.Module):
    """Frame tokens + one token for the rally so far (added to every frame) -> shot type and direction given the type."""

    def __init__(self, sizes, n_rally, T, d=96, blocks=3, heads=4, drop=0.2, n_types=18):
        super().__init__()
        self.inp = nn.ModuleList([nn.Sequential(nn.Linear(s, d), nn.GELU(), nn.Linear(d, d)) for s in sizes])
        self.rally = nn.Sequential(nn.Linear(n_rally, d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, d))
        self.kind, self.time = nn.Parameter(torch.randn(len(sizes) + 1, d) * 0.02), nn.Parameter(torch.randn(T, 1, d) * 0.02)
        self.blocks = nn.ModuleList([Block(d, heads, drop) for _ in range(blocks)]); self.norm = nn.LayerNorm(d)
        self.mix = nn.Sequential(nn.Linear(3 * d, 2 * d), nn.GELU(), nn.Dropout(drop)); self.out_type = nn.Linear(2 * d, n_types)
        self.te = nn.Embedding(n_types, 2 * d); self.out_dir = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, 3))

    def forward(self, tok, rally):
        r = self.rally(rally); T = tok[0].shape[1]
        z = torch.stack([f(t) for f, t in zip(self.inp, tok)] + [r[:, None].expand(-1, T, -1)], 2) + self.kind + self.time
        for b in self.blocks:
            z = b(z)
        z = self.norm(z); return self.mix(torch.cat([z[:, -1, -1], z.mean((1, 2)), r], -1))

    def direction(self, h, y):
        return self.out_dir(h + self.te(y))
