"""The 3D rally as it is known at each moment: both players and the shuttle at 10 steps a second, nothing read ahead.

    python scripts/eval/track_live.py --file XHAT.csv --tracks DIR --move-dir DIR --perception DIR --out live.npz

At every step the flight in the air is refitted (perception/flight3d.py fit_flights, no end point) on the tracked frames
from the last hit up to that step, so a step holds only what a viewer has seen by then. Feet and joints are the ones of
that frame. The hit times themselves come from the hit detector, which looks a few frames to either side of each hit.
Court axes: x from the centre line, y from the net, + = far half, z up, metres; joints in body heights relative to the
feet. One row per step: match (index), set, rally, label frame, last x̂ hit (row of the hits table, -1 = none), body
(2 near/far, 13, 2), feet (2, 2), shuttle (x, y, z, vx, vy, vz), log fit error, seconds since the last hit, shuttle seen, and sight
(4): where the camera's line of sight to the shuttle passes the near and the far baseline (sideways and height at each).
One camera says little about depth in mid-flight, so the sight line is kept beside the fitted position.
"""
import argparse
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from rallychain.flight.movement import BLOCK, CONF, JOINTS, settled  # noqa: E402
from rallychain.flight.seq import hits_table, label_rate  # noqa: E402
from rallychain.splits import assert_no_canary, assert_no_test  # noqa: E402

RATE, LONGEST = 10, 3.0        # steps a second; a flight is not followed for longer than this (s)


def one(job):
    mi, g, a = job; sys.path.insert(0, a.perception)
    import camera
    import flight3d
    import physics
    camera.FIT = True; m = g.match.iloc[0]; W = f"{a.tracks}/{m}"; H = np.load(f"{W}/H.npy"); cam = camera.calibrate(H)
    fps = float(open(f"{W}/fps.txt").read().split()[0]); dt = 1 / fps; stride = max(1, round(fps / RATE))
    raw = pd.read_csv(f"{W}/rallies_ball.csv").set_index("Frame"); mv = pd.read_csv(f"{a.move_dir}/{m}_movement.csv.gz")
    kp, ft = [], []
    for s in ("near", "far"):
        q = mv[[f"{s}_{j}_{c}" for j in JOINTS for c in "uvc"]].to_numpy(float).reshape(len(mv), -1, 3)
        uv = np.where(q[..., 2:] >= CONF, q[..., :2], np.nan); torso = np.linalg.norm(q[:, 1:3, :2].mean(1) - q[:, 7:9, :2].mean(1), axis=1)
        kp.append((uv - q[:, 11:13, :2].mean(1, keepdims=True)) / (np.nanmedian(torso) / 0.3) * np.array([1.0, -1.0])); ft.append(mv[[f"{s}_x", f"{s}_y"]].to_numpy(float))
    kp, ft = np.stack(kp, 1), np.stack(ft, 1); hits = {k: d for k, d in g.groupby(["set", "rally"])}; R, fl = [], []

    C = -cam["R"].T @ cam["t"]; Ki = np.linalg.inv(cam["K"])

    def sight(uv):
        d = cam["R"].T @ (Ki @ np.r_[uv, 1.0]); q = [C + (y - C[1]) / d[1] * d for y in (13.4, 0.0)]
        return [q[0][0] - 3.05, q[0][2], q[1][0] - 3.05, q[1][2]]

    def foot(i, s):
        M = mv.loc[i]; fh = np.array([M[f"{s}_x"], M[f"{s}_y"]], float)
        if not np.isfinite(fh).all():
            return np.array([3.05, 3.0 if s == "far" else 10.4])
        k = np.zeros((1, 2, 17, 3)); sl = 0 if s == "near" else 1
        k[0, sl, 15:17] = [[M[f"{s}_{j}_{c}"] for c in "uvc"] for j in ("lank", "rank")]; k = np.nan_to_num(k)
        if (k[0, sl, 15:17, 2] > 0.4).all():   # feet below the ankles in the image, as scripts/eval/cut_refit.py
            w = np.linalg.solve(H, [fh[0] * camera.U + 25, fh[1] * camera.U + 150, 1.0]); d = w[1] / w[2] - k[0, sl, 15:17, 1].mean(); k[0, sl, 15:17, 1] += np.clip(d, 0, 40)
        return flight3d._front_m(dict(kp=k, H=H), 0, s, fh)
    for (st, ra), d in mv.groupby(["set", "rally"]):
        h = hits.get((st, ra)); lf, cf, ix = d.label_frame.to_numpy(float), d.clip_frame.to_numpy(int), d.index.to_numpy(); T = raw.reindex(cf)
        UV = np.nan_to_num(T[["X", "Y"]].to_numpy(float)); V = T.Visibility.fillna(0).to_numpy() > 0
        V = V & ~(np.r_[False, np.linalg.norm(np.diff(UV, axis=0), axis=1) > 90] & np.r_[False, V[:-1]])
        hi = np.array([int(np.argmin(np.abs(lf - f))) for f in h.frame]) if h is not None else np.array([], int); start = {}
        for i in range(0, len(d), stride):
            k = np.searchsorted(hi, i, "right") - 1; r = dict(i=ix[i], set=st, rally=ra, frame=lf[i], hit=h.index[k] if k >= 0 else -1, since=(i - hi[k]) * dt if k >= 0 else np.nan, seen=(u := np.flatnonzero(settled(cf[max(0, i - a.block):i + 1], cf[i], a.block))[-2:] + max(0, i - a.block)).size > 0 and V[u].any()); R.append(r)
            w = [n for n in u[::-1] if V[n]]; r["sight"] = sight(UV[w[0]]) if w else [np.nan] * 4
            if k < 0 or i - hi[k] < 3 or (i - hi[k]) * dt > LONGEST:
                continue
            j = hi[k]; v = V[j:i + 1] & settled(cf[j:i + 1], cf[i], a.block)
            if v.sum() < 3:
                continue
            if k not in start:
                s = h.side.iloc[k]; f0 = foot(ix[j], s); f = np.flatnonzero(v)[0]; ph = physics.plane_point(cam, UV[j + f], f0) if f <= 2 else np.r_[f0, 1.5]; ph[2] = np.clip(ph[2], .05, 3.5); start[k] = ph
            fl.append((len(R) - 1, dict(uv=UV[j:i + 1], vis=v, ph=start[k], pe=None, ans=False)))
    S = np.full((len(R), 7), np.nan, np.float32); o = np.argsort([len(f[1]["uv"]) for f in fl])
    for b in range(0, len(o), 256):
        c = [fl[i] for i in o[b:b + 256]]
        for (r, _), res in zip(c, flight3d.fit_flights(cam, [f[1] for f in c], dt, iters=a.iters)):
            P = res["P"]; v = (P[-1] - P[-2]) / dt; S[r] = [P[-1, 0] - 3.05, 6.7 - P[-1, 1], P[-1, 2], v[0], -v[1], v[2], np.log(res["rms"] + .1)]
    R = pd.DataFrame(R); i = R.pop("i").to_numpy(); L = np.array(R.pop("sight").tolist(), np.float32); f = np.stack([ft[i, :, 0] - 3.05, 6.7 - ft[i, :, 1]], -1); R.insert(0, "match", mi)
    return mi, R, kp[i].astype(np.float32), f.astype(np.float32), S, L


def main():
    ap = argparse.ArgumentParser()
    for k in ("file", "tracks", "move-dir", "perception", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--procs", type=int, default=4); ap.add_argument("--limit", type=int); ap.add_argument("--iters", type=int, default=30); ap.add_argument("--block", type=int, default=BLOCK, help="frames the shuttle tracker reads at a time: a sighting counts once its block has ended (1 = at once)")
    a = ap.parse_args(); raw = pd.read_csv(a.file); assert_no_test(raw.match); assert_no_canary(raw.match)
    x = label_rate(hits_table(raw)); G = [(i, g, a) for i, (_, g) in enumerate(x.groupby("match", sort=False))][:a.limit]; names = [g.match.iloc[0] for _, g, _ in G]
    with mp.get_context("fork").Pool(a.procs) as pool:
        out = sorted(pool.imap_unordered(one, G), key=lambda r: r[0])
    R = pd.concat([o[1] for o in out], ignore_index=True)
    np.savez_compressed(a.out, matches=names, body=np.concatenate([o[2] for o in out]), feet=np.concatenate([o[3] for o in out]), shuttle=np.concatenate([o[4] for o in out]), sight=np.concatenate([o[5] for o in out]), **{c: R[c].to_numpy() for c in R})
    print(f"{len(R)} steps, shuttle placed in {np.isfinite(np.concatenate([o[4] for o in out])[:, 0]).mean():.3f}")


if __name__ == "__main__":
    main()
