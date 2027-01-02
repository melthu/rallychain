"""Compare the 3D flight model with the boosted trees on the same target strokes.

    python scripts/eval/flight_compare.py --file /path/xhat_wxtfc_69_A0.csv --tag wxtfc_69 --seeds 0 1

Rows: today's video model (lgbm_fe5_tuned@xhat3d_<tag>, scripts/eval/xhat_gap.py), LightGBM on the flight model's own
inputs (last 4 states and flights + earlier-rally memory; fitted here, one process per fold), the flight model per seed
and averaged, and two-way averages with the weight picked on the other folds.
"""
import argparse
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from rallychain.eval.models import _inner_es  # noqa: E402
from rallychain.eval.scorers import _g1  # noqa: E402
from rallychain.flight.seq import build  # noqa: E402
from rallychain.lgbm_features import PARAMS, REG  # noqa: E402
from rallychain.splits import N_FOLDS  # noqa: E402
from rallychain.xhat_gap import label_table  # noqa: E402


def tree_table(D, lags=4):
    q, S = D["q"], D["S"]; F = np.where(D["usable"][:, None], D["F"], np.nan)
    hit, st, n = q.hit.to_numpy(), q.start.to_numpy(), q.n_hist.to_numpy(); m = hit >= 0; h = np.maximum(hit, 0)
    pick = lambda A, k, ok: np.where(ok[:, None], A[np.maximum(k, 0)], np.nan)  # noqa: E731
    X = [pick(S, h, m), n[:, None], pick(D["mem"], h, m)]
    for j in range(1, lags + 1):
        k = np.where(m, hit - j, st + n - j)
        ok = (k >= st) & (k >= 0) & ~(~m & (j == 1))   # before a missed hit, the last flight's fit runs past it
        X += [pick(F, k, ok), pick(S, k, ok)]
    return np.concatenate(X, 1)


def fit_tree(job):
    import lightgbm as lgb
    X, y, fold, match, f = job; tr, te = fold != f, fold == f
    es = np.isin(match, list(_inner_es(match[tr], f))) & tr; fit = tr & ~es
    par = {**PARAMS, **REG, "learning_rate": 0.03, "feature_fraction": 0.6, "lambda_l2": 10.0, "num_threads": 1, "seed": 0}
    b = lgb.train(par, lgb.Dataset(X[fit], y[fit]), 4000, valid_sets=[lgb.Dataset(X[es], y[es])],
                  callbacks=[lgb.early_stopping(40, verbose=False)])
    return f, b.predict(X[te])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--split", default="A"); ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    a = ap.parse_args(); base = "results/oof/eval/g1/"
    x = pd.read_csv(a.file); lab = label_table(a.split, x.match.unique()); D = build(lab, x[x.match.isin(set(lab.match))])
    y, fold, idx = D["y"], D["fold"], D["q"].lab_idx.to_numpy(); X = tree_table(D)
    with mp.get_context("spawn").Pool(4) as pool:
        T = np.zeros((len(y), 18))
        for f, P in pool.imap_unordered(fit_tree, [(X, y, fold, D["match"], f) for f in range(N_FOLDS)]):
            T[fold == f] = P

    def load(name, s):
        z = np.load(f"{base}{name}/{a.split}_s{s}.npz"); o = pd.Series(np.arange(len(z["idx"])), index=z["idx"]).loc[idx].to_numpy()
        assert (z["y"][o] == y).all() and (z["fold"][o] == fold).all()
        return {k: z[k][o] for k in z.files}
    today = load(f"lgbm_fe5_tuned@xhat3d_{a.tag}", 0); fl = [load(f"flightnet@{a.tag}", s) for s in a.seeds]
    nl = lambda P: -np.log(np.clip(P[np.arange(len(y)), y] / P.sum(1), 1e-12, 1))  # noqa: E731

    def blend(A, B):
        P = np.zeros_like(A)
        for f in range(N_FOLDS):
            tr = fold != f; w = min(np.arange(0, 1.01, 0.05), key=lambda w: nl(w * A + (1 - w) * B)[tr].mean())
            P[~tr] = (w * A + (1 - w) * B)[~tr]
        return P
    avg = sum(z["P"] for z in fl) / len(fl)
    M = {"today": today["P"], "trees_3d_inputs": T, **{f"flight_s{s}": z["P"] for s, z in zip(a.seeds, fl)}, "flight_mean": avg,
         "flight_mean+today": blend(avg, today["P"]), "trees_3d_inputs+today": blend(T, today["P"])}
    good, miss = fl[0]["good"], fl[0]["hit"] < 0; rows = []
    for k, P in M.items():
        n = nl(P); r = _g1(P, y)
        rows.append(dict(model=k, **{c: r[c] for c in ("nll", "top1", "top3", "ece")}, nll_readable=n[good].mean(),
                         nll_unreadable=n[~good & ~miss].mean(), nll_missed=n[miss].mean(), **{f"fold{f}": n[fold == f].mean() for f in range(N_FOLDS)}))
    R = pd.DataFrame(rows).round(4); os.makedirs("results/flight", exist_ok=True)
    R.to_csv(f"results/flight/{a.tag}_{a.split}.csv", index=False); print(R.to_string(index=False))
    med = np.nanmedian
    print(f"landing vs label: today {med(today['land_err_m']):.3f} m, flight {[round(float(med(z['land_err'])), 3) for z in fl]}; "
          f"readable only {med(today['land_err_m'][good]):.3f} / {med(fl[0]['land_err'][good]):.3f}; "
          f"net height vs fitted flight {med(fl[0]['netz_err']):.3f} m")


if __name__ == "__main__":
    main()
