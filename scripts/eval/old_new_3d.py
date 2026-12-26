"""Compare saved next-shot forecasts on the same strokes (log loss vs ShuttleSet labels), with a by-match interval.

    python scripts/eval/old_new_3d.py --file /path/xhat.csv --models MODEL ... --pairs A=B ... --out results/flight/x.csv

MODEL = folder under results/oof/eval/g1. Only targets of the matches in --file are scored. A pair A=B reports B minus A
(negative = B better) with a 95% bootstrap over matches; A+B in place of a model = average with the weight picked on the
other folds.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from rallychain.eval.scorers import _g1  # noqa: E402
from rallychain.splits import N_FOLDS  # noqa: E402
from rallychain.xhat_gap import label_table  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True); ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--pairs", nargs="*", default=[]); ap.add_argument("--out")
    ap.add_argument("--wide", help="x̂ file of runs that covered more matches than --file"); ap.add_argument("--split", default="A")
    ap.add_argument("--without", help="flag column of --file (e.g. court_uncatchable): leave its matches out of the scores")
    a = ap.parse_args()
    key = ["match", "set", "rally", "key"]

    def targets(path):
        lab = label_table(a.split, pd.read_csv(path, usecols=["match"]).match.unique())
        lab["key"] = lab.groupby("match").cumcount()   # position in the match
        return lab[lab.is_target]
    T = [targets(p) for p in (a.file, a.wide) if p]; t = T[0]; keys = pd.MultiIndex.from_frame(t[key]); assert keys.is_unique
    y, fold, match = t.y.to_numpy(), t.fold.to_numpy(), t.match.to_numpy()
    nl = lambda P: -np.log(np.clip(P[np.arange(len(y)), y] / P.sum(1), 1e-12, 1))  # noqa: E731

    def load(name):
        if "+" in name:
            (A, _), (B, _) = map(load, name.split("+")); P = np.zeros_like(A)
            for f in range(N_FOLDS):
                tr = fold != f; w = min(np.arange(0, 1.01, 0.05), key=lambda w: nl(w * A + (1 - w) * B)[tr].mean())
                P[~tr] = (w * A + (1 - w) * B)[~tr]
            return P, None
        z = np.load(f"results/oof/eval/g1/{name}/{a.split}_s0.npz")
        w = next(w for w in T if len(w) == len(z["idx"]) and set(w.index) == set(z["idx"]))   # the run's own stroke table
        o = pd.Series(np.arange(len(w)), index=pd.MultiIndex.from_frame(w.loc[z["idx"], key])).loc[keys].to_numpy()
        assert (z["y"][o] == y).all() and (z["fold"][o] == fold).all()
        return z["P"][o] / z["P"][o].sum(1, keepdims=True), z["land_err" if "land_err" in z.files else "land_err_m"][o]
    use = np.ones(len(y), bool)
    if a.without:
        fl = pd.read_csv(a.file, usecols=["match", a.without]); use = ~np.isin(match, fl.match[fl[a.without].astype(bool)].unique())
        print(f"without {a.without}: {use.sum()} of {len(y)} targets")
    L, rows = {}, []
    for m in a.models:
        P, e = load(m); L[m] = nl(P); r = _g1(P[use], y[use])
        rows.append(dict(model=m, n=int(use.sum()), **{c: r[c] for c in ("nll", "top1", "top3", "ece")},
                         landing_median_m=np.nan if e is None or np.isnan(e).all() else np.nanmedian(e[use]),
                         **{f"fold{f}": L[m][use & (fold == f)].mean() for f in range(N_FOLDS)}))
    R = pd.DataFrame(rows).round(4); print(R.to_string(index=False))
    if a.out:
        R.to_csv(a.out, index=False)
    ids, g = np.unique(match[use], return_inverse=True); n = np.bincount(g); rng = np.random.default_rng(0)
    for p in a.pairs:
        A, B = p.split("="); d = np.bincount(g, (L[B] - L[A])[use]); s = rng.integers(0, len(ids), (4000, len(ids)))
        lo, hi = np.percentile(d[s].sum(1) / n[s].sum(1), [2.5, 97.5])
        print(f"{B} minus {A}: {d.sum() / n.sum():+.4f} [{lo:+.4f}, {hi:+.4f}], better in {(d < 0).sum()} of {len(ids)} matches")


if __name__ == "__main__":
    main()
