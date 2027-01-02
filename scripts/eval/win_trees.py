"""Who wins the rally at each hit: tree models on the 3D rally, on ShuttleSet labels, or on both.

    python scripts/eval/win_trees.py --prep PREP.pkl --out DIR --arms 3d labels --seed 0 [--folds 0 1 2 3 4]

labels = today's model (value_ens_lr001: 4-way trees x 3, hazard trees, logistic) retrained on these matches only.
3d = the same recipe on rallychain/flight/rally_state.py. _noscore leaves out score, set and rally number, _score adds
them. Saves p (chance that the player about to hit wins) per arm, row order = PREP's strokes.
"""
import argparse
import os
import pickle
import sys
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from rallychain.flight.rally_state import state  # noqa: E402
from rallychain.value_fe import build_value_fe  # noqa: E402

warnings.filterwarnings("ignore")
SCORE = ["score_hitter", "score_opponent", "score_diff", "score_max", "set", "rally"]


def table(Z, arm):
    base, _, opt = arm.partition("_"); d = Z["d"]; L = build_value_fe(d, ("frame", "rally", "tempo", "stretch"))
    if base == "labels":
        return L.drop(columns=SCORE) if opt == "noscore" else L
    V = state(Z, d.step.to_numpy(), d.far.to_numpy()).set_axis(d.index); V["serve"] = (d.ball_round == 1).astype(float)
    V = V.drop(columns=[c for c in V if "_body" in c]) if "nobody" in opt else V
    return pd.concat([V, L[SCORE]], axis=1) if "score" in opt else pd.concat([V.add_prefix("v_"), L], axis=1) if base == "both" else V


def members(X, d, f, seed):
    win, last, tr = d.win.to_numpy(), d.is_last.to_numpy(), (d.fold != f).to_numpy(); te = ~tr; B = dict(subsample=0.8, subsample_freq=1, colsample_bytree=0.8 if X.shape[1] < 150 else 0.4, reg_lambda=5.0, verbose=-1, n_jobs=1)
    R, M = dict(n_estimators=400, learning_rate=0.01, num_leaves=7, min_child_samples=500), dict(n_estimators=400, learning_rate=0.02, num_leaves=15, min_child_samples=200)
    fit = lambda p, rows, y, s=seed: lgb.LGBMClassifier(**B, **p, random_state=s).fit(X[rows], y[rows]).predict_proba(X[te])  # noqa: E731
    Q = np.mean([fit(R, tr, 2 * last + win, seed * 100 + b) for b in range(3)], 0); h, w, c = fit(M, tr, last)[:, 1], fit(M, tr & last, win)[:, 1], fit(R, tr & ~last, win)[:, 1]
    Xn = X.copy()
    for k in Xn.columns[[str(t) == "category" for t in Xn.dtypes]]:
        Xn[k] = Xn[k].cat.codes.astype(float)
    Xn = pd.get_dummies(Xn, columns=[k for k in ("prev1", "prev2", "prev3") if k in Xn], dtype=float).astype(float); lr = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), LogisticRegression(C=0.001, max_iter=1000))
    return dict(tree4=Q[:, 1] + Q[:, 3], hazard=h * w + (1 - h) * c, logistic=lr.fit(Xn[tr], win[tr]).predict_proba(Xn[te])[:, 1])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--prep", required=True); ap.add_argument("--out", required=True); ap.add_argument("--arms", nargs="+", required=True); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); Z = pickle.load(open(a.prep, "rb")); d = Z["d"]; os.makedirs(a.out, exist_ok=True); t0 = time.time()
    for arm in a.arms:
        X = table(Z, arm); P = {}
        for f in sorted(d.fold.unique()):
            for k, p in members(X, d, f, a.seed).items():
                P.setdefault(k, np.full(len(d), np.nan))[(d.fold == f).to_numpy()] = p
        np.savez_compressed(f"{a.out}/{arm}_s{a.seed}.npz", p=np.mean(list(P.values()), 0), **P); print(arm, X.shape, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
