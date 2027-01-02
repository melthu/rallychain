"""Both players' last half second before each hit, from the per-frame movement files (<match>_movement.csv.gz).

For every predicted hit, frames at (cut + 0, 0.1, 0.2, 0.3, 0.45 s) before the hit are read; nothing after the hit
minus `cut` is used. A predicted hit can be a few frames late, so cut > 0 is the check that a gain does not come
from the follow-through.
  feet   feet of the hitter and the opponent relative to where they are at the last frame read, metres, hitter's frame
  pose   13 joints (nose, arms, legs) relative to the feet, in body heights, sideways + = right in the
         hitter's frame: the hitter at the first four times, the opponent at the last one
"""
from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd

LAGS = np.array([0.0, 0.1, 0.2, 0.3, 0.45])
JOINTS = ["nose", "lsho", "rsho", "lelb", "relb", "lwri", "rwri", "lhip", "rhip", "lknee", "rknee", "lank", "rank"]
CONF = 0.3
BLOCK = 3        # frames the shuttle tracker (WASB) reads at a time


def settled(clip_frame, t, block=BLOCK):
    """Which shuttle sightings are known at clip frame t: the tracker reads the clip in separate blocks of `block` frames
    (0-2, 3-5, ...), so a sighting exists only once the last frame of its block has been seen."""
    return np.asarray(clip_frame) // block * block + block - 1 <= t


def cutoffs(x: pd.DataFrame, cut: float):
    """Seconds before each hit at which watching stops: `cut`, or one frame after the opponent's hit if that is later."""
    dt = (x.groupby("rally_id").frame.diff() / x.fps).to_numpy(float)
    return np.where(np.isfinite(dt), np.minimum(cut, np.maximum(dt - 1 / x.fps.to_numpy(float), 0)), cut)


def movement(x: pd.DataFrame, folder: str, cut=0.0, where=False):
    """x: seq.hits_table output (row order = hits); cut: seconds, one number or one per hit.
    Returns (feet (H, 16), pose (H, 13 * 2 * 5)), NaN = not seen; with where=True also both players' feet at the
    last frame read, (H, 4): hitter u, d, opponent u, d as in seq.STATE."""
    cut = np.broadcast_to(np.asarray(cut, float), len(x)); now = np.full((len(x), 4), np.nan)
    H = len(x); feet = np.full((H, len(LAGS), 4), np.nan); pose = np.full((H, 5, len(JOINTS), 2), np.nan)
    for m, g in x.groupby("match", sort=False):
        p = os.path.join(folder, f"{m}_movement.csv.gz")
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p); kd = d.set.to_numpy() * 1000 + d.rally.to_numpy(); fr = d.label_frame.to_numpy(float)
        key = kd * 1e7 + fr; o = np.argsort(key, kind="stable"); key = key[o]
        ft = {s: d[[f"{s}_x", f"{s}_y"]].to_numpy(float)[o] for s in ("near", "far")}
        jt, sc = {}, {}
        for s in ("near", "far"):
            q = d[[f"{s}_{j}_{c}" for j in JOINTS for c in "uvc"]].to_numpy(float)[o].reshape(len(d), -1, 3)
            uv = np.where(q[..., 2:] >= CONF, q[..., :2], np.nan)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)   # frames where a player is not seen
                torso = np.linalg.norm(np.nanmean(q[:, 1:3, :2], 1) - np.nanmean(q[:, 7:9, :2], 1), axis=1)
            sc[s] = np.nanmedian(torso) / 0.3           # body height in px: one scale per side and match
            foot = q[:, 11:13, :2].mean(1, keepdims=True)
            jt[s] = (uv - foot) / sc[s] * np.array([1.0, -1.0])
        rows = g.index.to_numpy(); hk = (g.set.to_numpy() * 1000 + g.rally.to_numpy()) * 1e7 + g.frame.to_numpy(float)
        fps = g.fps.to_numpy(float); far = (g.side == "far").to_numpy(); sg = np.where(far, -1.0, 1.0)
        fi = []
        for t in LAGS:
            want = hk - np.round((cut[rows] + t) * fps) + 0.25        # last frame at or before the wanted time
            i = np.searchsorted(key, want) - 1; ok = (i >= 0) & (want - key[np.maximum(i, 0)] < 3); fi.append((np.maximum(i, 0), ok))

        def side(A, i, own):
            f = far if own else ~far
            return np.where(f.reshape((-1,) + (1,) * (A["far"].ndim - 1)), A["far"][i], A["near"][i])
        i0, ok0 = fi[0]
        a0, b0 = side(ft, i0, True), side(ft, i0, False)
        now[rows] = np.where(ok0[:, None], np.c_[sg * (a0[:, 0] - 3.05), sg * (a0[:, 1] - 6.7), sg * (b0[:, 0] - 3.05), -sg * (b0[:, 1] - 6.7)], np.nan)
        for a, (i, ok) in enumerate(fi):
            for b, own in ((0, True), (2, False)):
                delta = (side(ft, i, own) - side(ft, i0, own)) * sg[:, None]
                feet[rows, a, b:b + 2] = np.where((ok & ok0)[:, None], delta, np.nan)
            if a < 4:
                J = side(jt, i, True) * np.stack([sg, np.ones_like(sg)], 1)[:, None]
                pose[rows, a] = np.where(ok[:, None, None], J, np.nan)
        J = side(jt, i0, False) * np.stack([sg, np.ones_like(sg)], 1)[:, None]
        pose[rows, 4] = np.where(ok0[:, None, None], J, np.nan)
    out = feet[:, 1:].reshape(H, -1), pose.reshape(H, -1)
    return out + (now,) if where else out
