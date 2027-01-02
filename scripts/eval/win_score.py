"""Score "who's winning" forecasts at the hits and compare them with a reference, match by match.

    python scripts/eval/win_score.py --prep PREP.pkl --dir DIR --runs 3d_s0 net:TAG_s0 3d_s0+net:TAG_s0 --ref labels_s0

A run is DIR/NAME.npz (p per stroke), net:NAME = /tmp/rallywin/NAME_f*.npz of rally_win.py read at the step before each hit, or
several joined by + (their mean). Comma = seeds, averaged as forecasts. Log loss and AUC of the hitter winning the rally, by how many strokes were still to
come; the difference in log loss has a 95% interval from resampling matches. A coin flip scores 0.6931.
"""
import argparse
import glob
import os
import pickle

import numpy as np
from sklearn.metrics import roc_auc_score

GROUPS = [("all", 0, 999), ("last", 0, 0), ("1 left", 1, 1), ("2-3 left", 2, 3), ("4+ left", 4, 999)]


def read(name, a, d):
    if "+" in name:
        return np.mean([read(n, a, d) for n in name.split("+")], 0)
    if "," in name:
        b, s = name.rsplit("_s", 1); return np.mean([read(f"{b}_s{k}", a, d) for k in s.split(",")], 0)
    if not name.startswith("net:"):
        return np.load(f"{a.dir}/{name}.npz")["p"]
    p = np.nan
    for f in sorted(glob.glob(f"{a.net_dir}/{name[4:]}_f*.npz")):
        q = np.load(f)["p_near"]; p = np.where(np.isfinite(q), q, p)
    s = d.step.to_numpy(); q = np.where(s >= 0, p[np.maximum(s, 0)], np.nan); return np.where(np.isfinite(q), np.where(d.far, 1 - q, q), np.where(s >= 0, np.nan, 0.5))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--prep", required=True); ap.add_argument("--dir", required=True); ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--ref", required=True)
    ap.add_argument("--net-dir", default="/tmp/rallywin"); ap.add_argument("--folds", nargs="+", type=int); ap.add_argument("--boot", type=int, default=4000); a = ap.parse_args()
    d = pickle.load(open(a.prep, "rb"))["d"]; y, e = d.win.to_numpy(), d.to_end.to_numpy(); P = {n: read(n, a, d) for n in [a.ref, *a.runs]}; use = np.isfinite(np.stack(list(P.values()))).all(0) & (d.fold.isin(a.folds).to_numpy() if a.folds else True)
    m = d.match.astype("category").cat.codes.to_numpy(); W = np.random.default_rng(0).multinomial(m.max() + 1, np.ones(m.max() + 1) / (m.max() + 1), a.boot); print(f"{use.sum()} of {len(d)} strokes, {len(set(m[use]))} matches; v {a.ref}")
    loss = {n: -np.log(np.clip(np.where(y == 1, p, 1 - p), 1e-6, 1)) for n, p in P.items()}
    for n, p in P.items():
        print(n)
        for g, lo, hi in GROUPS:
            k = use & (e >= lo) & (e <= hi); N = np.bincount(m[k], minlength=m.max() + 1); G = np.bincount(m[k], (loss[n] - loss[a.ref])[k], m.max() + 1); b = np.percentile((W @ G) / (W @ N), [2.5, 97.5])
            Q = np.bincount(m[k], loss[n][k] - np.log(2), m.max() + 1); c = np.percentile((W @ Q) / (W @ N), [2.5, 97.5])
            print(f"   {g:9s} {k.sum():6d}  loss {loss[n][k].mean():.4f}  AUC {roc_auc_score(y[k], p[k]):.4f}  v coin flip {Q.sum() / N.sum():+.4f} [{c[0]:+.4f}, {c[1]:+.4f}]" + (f"  v ref {G.sum() / N.sum():+.4f} [{b[0]:+.4f}, {b[1]:+.4f}], better in {(G < 0).sum()}/{(N > 0).sum()}" if n != a.ref else ""))


if __name__ == "__main__":
    main()
