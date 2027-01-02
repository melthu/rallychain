"""Refit the flight still in the air from the track up to a cutoff before the next hit.

    python scripts/eval/cut_refit.py --file /path/xhat.csv --tracks DIR --move-dir DIR --perception DIR --cut 0.3 --out cut0.3.npz

For every predicted hit k with an earlier hit in its rally, flight k-1 is fitted (perception/flight3d.py fit_flights,
least-squares camera) on the frames from hit k-1 to the cutoff (rallychain/flight/movement.py cutoffs). Not used: where
the flight ends, who hits it next, or any later frame (a sighting whose tracker block ends after the cutoff included). The feet in --move-dir and
--tracks/<match>/H.npy must use the same court. --perception: folder with flight3d.py, physics.py, camera.py of
branch claude/perception-hillclimb (3a314f6; 73ba01e for the corrected court). Output rows follow the hits table; NaN = fewer than 3 tracked frames.
Columns (hitter k's frame): launch u, d, z, logv, elev, azim in the OPPONENT's frame; where the fit puts the shuttle at
the cutoff (u, d, z); floor point (u, d) and seconds to it from the cutoff; log fit error; tracked frames; seconds since the opponent's hit.
"""
import argparse
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from rallychain.flight.movement import BLOCK, cutoffs, settled  # noqa: E402
from rallychain.flight.seq import hits_table, label_rate  # noqa: E402
from rallychain.splits import assert_no_canary, assert_no_test  # noqa: E402


def one(job):
    g, a = job; sys.path.insert(0, a.perception)
    import camera
    import flight3d
    import physics
    camera.FIT = True; m = g.match.iloc[0]; W = f"{a.tracks}/{m}"
    out = np.full((len(g), 15), np.nan)
    H = np.load(f"{W}/H.npy"); cam = camera.calibrate(H); dt = 1 / float(open(f"{W}/fps.txt").read().split()[0])
    raw = pd.read_csv(f"{W}/rallies_ball.csv").set_index("Frame")
    mv = pd.read_csv(f"{a.move_dir}/{m}_movement.csv.gz")
    seg = {k: (d.label_frame.to_numpy(float), d.clip_frame.to_numpy(int), d.index.to_numpy()) for k, d in mv.groupby(["set", "rally"])}
    fl, rows, meta = [], [], []
    for r in range(1, len(g)):
        p, q = g.iloc[r - 1], g.iloc[r]
        if p.rally_id != q.rally_id or (q.set, q.rally) not in seg:
            continue
        lf, cf, ix = seg[(q.set, q.rally)]
        i0 = int(np.argmin(np.abs(lf - p.frame))); i1 = int(np.searchsorted(lf, q.frame - q.cut * q.fps + 0.25)) - 1
        out[r, 14] = q.since - q.cut
        if i1 - i0 < 3:
            continue
        R = raw.reindex(cf[i0:i1 + 1]); uv = R[["X", "Y"]].to_numpy(float); v = R.Visibility.fillna(0).to_numpy() > 0; v &= settled(cf[i0:i1 + 1], cf[i1], a.block)
        jump = np.r_[False, np.linalg.norm(np.diff(uv, axis=0), axis=1) > 90] & v & np.r_[False, v[:-1]]; v &= ~jump
        if v.sum() < 3:
            continue
        M = mv.loc[ix[i0]]; s = p.side; fh = np.array([M[f"{s}_x"], M[f"{s}_y"]], float)
        if not np.isfinite(fh).all():
            fh = np.array([3.05, 3.0 if s == "far" else 10.4])
        kp = np.zeros((1, 2, 17, 3)); sl = 0 if s == "near" else 1
        kp[0, sl, 15:17] = [[M[f"{s}_{j}_{c}"] for c in "uvc"] for j in ("lank", "rank")]; kp = np.nan_to_num(kp)
        if (kp[0, sl, 15:17, 2] > 0.4).all():   # feet below the ankles in the image (perception ANKLE_PX): same shift for both
            w = np.linalg.solve(H, [fh[0] * camera.U + 25, fh[1] * camera.U + 150, 1.0]); d = w[1] / w[2] - kp[0, sl, 15:17, 1].mean()
            kp[0, sl, 15:17, 1] += np.clip(d, 0, 40)
        fh = flight3d._front_m(dict(kp=kp, H=H), 0, s, fh); f = np.flatnonzero(v)[0]
        ph = physics.plane_point(cam, uv[f], fh) if f <= 2 else np.r_[fh, 1.5]; ph[2] = np.clip(ph[2], .05, 3.5)
        fl.append(dict(uv=np.nan_to_num(uv), vis=v, ph=ph, pe=None, ans=False)); rows.append(r); meta.append((p.side, q.side))
    o = np.argsort([len(f["uv"]) for f in fl])
    for b in range(0, len(o), 256):
        ids = o[b:b + 256]
        for i, res in zip(ids, flight3d.fit_flights(cam, [fl[i] for i in ids], dt)):
            x, P = res["x"], res["P"][-1]; so, sh = (1.0 if s == "near" else -1.0 for s in meta[i])   # opponent, hitter
            lx, ly, lt = flight3d._land(x, dt); v = x[3:]
            out[rows[i], :14] = [so * (x[0] - 3.05), so * (x[1] - 6.7), x[2], np.log(max(np.linalg.norm(v), .5)),
                                 np.arctan2(v[2], np.hypot(v[0], v[1])), np.arctan2(so * v[0], -so * v[1]),
                                 sh * (P[0] - 3.05), sh * (P[1] - 6.7), P[2], sh * (lx - 3.05), sh * (ly - 6.7),
                                 lt - (len(res["P"]) - 1) * dt, np.log(res["rms"] + .1), res["nvis"]]
    return g.index.to_numpy(), out


def main():
    ap = argparse.ArgumentParser()
    for k in ("file", "tracks", "move-dir", "perception", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--cut", type=float, required=True); ap.add_argument("--procs", type=int, default=4); ap.add_argument("--limit", type=int); ap.add_argument("--block", type=int, default=BLOCK, help="frames the shuttle tracker reads at a time: a sighting counts once its block has ended (1 = at once)")
    a = ap.parse_args(); raw = pd.read_csv(a.file); assert_no_test(raw.match); assert_no_canary(raw.match)
    x = label_rate(hits_table(raw)); x["cut"] = cutoffs(x, a.cut); x["since"] = x.groupby("rally_id").frame.diff() / x.fps
    G = [(g, a) for _, g in x.groupby("match", sort=False)][:a.limit]; out = np.full((len(x), 15), np.nan)
    with mp.get_context("fork").Pool(a.procs) as pool:
        for ix, o in pool.imap_unordered(one, G):
            out[ix] = o
    np.savez_compressed(a.out, cut=a.cut, feats=out, frame=x.frame.to_numpy())
    ok = np.isfinite(out[:, 0]); has = np.isfinite(out[:, 14])
    print(f"cut {a.cut}: fitted {ok.sum()} of {has.sum()} incoming flights")


if __name__ == "__main__":
    main()
