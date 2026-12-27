"""Refit every finished flight without the shuttle sightings that only exist after the next hit.

    python scripts/eval/end_refit.py --file XHAT.csv --tracks DIR --move-dir DIR --perception DIR --out XHAT_SETTLED.csv

The shuttle tracker reads the clip in blocks of 3 frames, so a sighting at the hit that ends a flight can rest on up to 2
later frames. A flight whose last block is not over at that hit is fitted again on the blocks that are (perception/flight3d.py
fit_flights) and its f3_* columns are replaced; the landing moves with the end point. End point = straight line through the
last 4 sightings, carried to the hit if at most 8 frames away. Fewer than 3 sightings: the flight is left empty. Other
flights, and the last of a rally, stay.
"""
import argparse
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from rallychain.flight.movement import BLOCK, settled  # noqa: E402
from rallychain.splits import assert_no_canary, assert_no_test  # noqa: E402

COLS = ["f3_z0", "f3_speed", "f3_elev", "f3_vdepth", "f3_vlat", "f3_apex", "f3_endz", "f3_end_dnet", "f3_end_x", "f3_land_dnet", "f3_land_x",
        "f3_land_t", "f3_hit_dnet", "f3_x0", "f3_y0", "f3_rms", "f3_nvis"]


def one(job):
    g, a = job; sys.path.insert(0, a.perception)
    import camera
    import flight3d
    import physics
    camera.FIT = True; W = f"{a.tracks}/{g.match.iloc[0]}"; H = np.load(f"{W}/H.npy"); cam = camera.calibrate(H); dt = 1 / float(open(f"{W}/fps.txt").read().split()[0])
    raw = pd.read_csv(f"{W}/rallies_ball.csv").set_index("Frame"); mv = pd.read_csv(f"{a.move_dir}/{g.match.iloc[0]}_movement.csv.gz")
    seg = {k: (d.label_frame.to_numpy(float), d.clip_frame.to_numpy(int), d.index.to_numpy()) for k, d in mv.groupby(["set", "rally"])}
    out = np.full((len(g), len(COLS)), np.nan); redo = np.zeros(len(g), bool); fl, rows = [], []

    def foot(M, s):
        fh = np.array([M[f"{s}_x"], M[f"{s}_y"]], float)
        if not np.isfinite(fh).all():
            return np.array([3.05, 3.0 if s == "far" else 10.4])
        kp = np.zeros((1, 2, 17, 3)); sl = 0 if s == "near" else 1
        kp[0, sl, 15:17] = [[M[f"{s}_{j}_{c}"] for c in "uvc"] for j in ("lank", "rank")]; kp = np.nan_to_num(kp)
        if (kp[0, sl, 15:17, 2] > 0.4).all():   # feet below the ankles in the image, as scripts/eval/cut_refit.py
            w = np.linalg.solve(H, [fh[0] * camera.U + 25, fh[1] * camera.U + 150, 1.0]); d = w[1] / w[2] - kp[0, sl, 15:17, 1].mean(); kp[0, sl, 15:17, 1] += np.clip(d, 0, 40)
        return flight3d._front_m(dict(kp=kp, H=H), 0, s, fh)

    def point(uv, f):
        p = physics.plane_point(cam, uv, f) if uv is not None and np.isfinite(uv[0]) else np.r_[f, 1.5]; p[2] = np.clip(p[2], .05, 3.5); return p
    for r in range(len(g) - 1):
        p, q = g.iloc[r], g.iloc[r + 1]
        if (p.set, p.rally) != (q.set, q.rally) or (q.set, q.rally) not in seg:
            continue
        lf, cf, ix = seg[(q.set, q.rally)]; i0, i1 = (int(np.argmin(np.abs(lf - f))) for f in (p.frame, q.frame)); known = settled(cf[i0:i1 + 1], cf[i1], a.block)
        if i1 - i0 < 3 or known.all():
            continue
        R = raw.reindex(cf[i0:i1 + 1]); v = (R.Visibility.fillna(0).to_numpy() > 0) & known; uv = np.nan_to_num(R[["X", "Y"]].to_numpy(float)); redo[r] = True
        first = pd.DataFrame(np.where(v[:, None], uv, np.nan)).interpolate(limit=8, limit_area="inside").to_numpy()[0]
        v &= ~(np.r_[False, np.linalg.norm(np.diff(uv, axis=0), axis=1) > 90] & np.r_[False, v[:-1]])
        if v.sum() < 3:
            continue
        k = np.flatnonzero(v)[-4:]; k = k[k >= k[-1] - 8]; n = i1 - i0
        end = np.array([np.polyval(np.polyfit(k, uv[k, d], 1), n) for d in (0, 1)]) if n - k[-1] <= 8 and len(k) >= 2 else None
        fl.append(dict(uv=uv, vis=v, ph=point(first, foot(mv.loc[ix[i0]], p.side)), pe=point(end, foot(mv.loc[ix[i1]], q.side)), ans=p.side != q.side)); rows.append(r)
    o = np.argsort([len(f["uv"]) for f in fl])
    for b in range(0, len(o), 256):
        ids = o[b:b + 256]
        for i, res in zip(ids, flight3d.fit_flights(cam, [fl[i] for i in ids], dt)):
            x, P = res["x"], res["P"]; s = -1 if g.side.iat[rows[i]] == "near" else 1; lx, ly, lt = flight3d._land(x, dt)
            out[rows[i]] = [x[2], np.linalg.norm(x[3:]), np.degrees(np.arctan2(x[5], np.hypot(x[3], x[4]))), s * x[4], x[3], P[:, 2].max(), P[-1, 2], s * (P[-1, 1] - 6.7),
                            P[-1, 0], s * (ly - 6.7), lx, lt, -s * (x[1] - 6.7), x[0], x[1], res["rms"], res["nvis"]]
    return g.index.to_numpy(), out, redo


def main():
    ap = argparse.ArgumentParser()
    for k in ("file", "tracks", "move-dir", "perception", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--procs", type=int, default=4); ap.add_argument("--block", type=int, default=BLOCK); a = ap.parse_args()
    x = pd.read_csv(a.file); assert_no_test(x.match); assert_no_canary(x.match); x = x.sort_values(["match", "set", "rally", "frame"], kind="stable").reset_index(drop=True)
    new = np.full((len(x), len(COLS)), np.nan); redo = np.zeros(len(x), bool)
    with mp.get_context("fork").Pool(a.procs) as pool:
        for ix, o, r in pool.imap_unordered(one, [(g, a) for _, g in x.groupby("match", sort=False)]):
            new[ix], redo[ix] = o, r
    y = x.copy(); y.loc[redo, COLS] = new[redo]; U = 330.0 / 6.7; s = np.where(x.side == "near", -1, 1)
    move = np.stack([y.f3_end_x - x.f3_end_x, s * (y.f3_end_dnet - x.f3_end_dnet)], 1) * U     # landing = where the shuttle is at the next hit
    y.loc[redo, ["landing_cx", "landing_cy"]] = (x[["landing_cx", "landing_cy"]].to_numpy(float) + move)[redo]
    y.to_csv(a.out, index=False); d = (y[COLS] - x[COLS]).abs()[redo]
    print(f"{redo.mean():.3f} of flights refitted, {np.isnan(new[redo, 0]).mean():.3f} of them left empty")
    print(d.describe(percentiles=[.5, .9]).loc[["50%", "90%"]].round(3).T.to_string())


if __name__ == "__main__":
    main()
