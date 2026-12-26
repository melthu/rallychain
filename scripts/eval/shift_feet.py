"""Move the feet in the per-frame movement files to a corrected court, using two exports of the same strokes.

    python scripts/eval/shift_feet.py --old OLD_XHAT.csv --new NEW_XHAT.csv --move-dir DIR --out DIR

Per match and court side, a floor-to-floor homography is fitted from the players' feet at every hit in OLD to the same
feet in NEW, then applied to every frame. Joint pixels are unchanged. The exports must have the same rows.
"""
import argparse
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

U = 49.18  # court units per metre


def feet(d, side):
    same = (d.side == side).to_numpy()
    return np.stack([(np.where(same, d[f"player_location_c{a}"], d[f"opponent_location_c{a}"]) - o) / U
                     for a, o in (("x", 25), ("y", 150))], 1)


def apply(h, p):
    q = np.c_[p, np.ones(len(p))] @ np.append(h, 1).reshape(3, 3).T
    return q[:, :2] / q[:, 2:]


def one(job):
    m, old, new, src, dst = job; f = f"{m}_movement.csv.gz"; res = []
    if not os.path.exists(os.path.join(src, f)):
        return m, None
    mv = pd.read_csv(os.path.join(src, f))
    for s in ("near", "far"):
        A, B = feet(old, s), feet(new, s); ok = np.isfinite(A).all(1) & np.isfinite(B).all(1); A, B = A[ok], B[ok]
        h = least_squares(lambda h: (apply(h, A) - B).ravel(), np.eye(3).ravel()[:8], loss="soft_l1", f_scale=0.05).x
        res.append(np.median(np.linalg.norm(apply(h, A) - B, axis=1)))
        mv[[f"{s}_x", f"{s}_y"]] = apply(h, mv[[f"{s}_x", f"{s}_y"]].to_numpy(float)).round(3)
    mv.to_csv(os.path.join(dst, f), index=False, compression=dict(method="gzip", compresslevel=1))
    return m, res


def main():
    ap = argparse.ArgumentParser()
    for k in ("old", "new", "move-dir", "out"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args(); o, n = pd.read_csv(a.old), pd.read_csv(a.new); k = ["match", "set", "rally", "frame", "hitter"]
    assert len(o) == len(n) and (o[k] == n[k]).all().all(), "the two exports must have the same rows"
    os.makedirs(a.out, exist_ok=True)
    with Pool(4) as p:
        R = p.map(one, [(m, o[o.match == m], n[n.match == m], a.move_dir, a.out) for m in n.match.unique()], chunksize=1)
    E = np.array([r for _, r in R if r is not None])
    print(f"{len(E)} matches; feet error after the shift, median over hits: near {np.median(E[:, 0]):.3f} m "
          f"(worst match {E[:, 0].max():.3f}), far {np.median(E[:, 1]):.3f} m (worst {E[:, 1].max():.3f})")


if __name__ == "__main__":
    main()
