"""Fit rally win-probability models out-of-fold (5-fold CV by match, 80 dev matches) and save
predictions + counterfactual Q(s, a) for every shot type.

    python scripts/run_value.py          # ~5 min on CPU
Writes results/value/oof.pkl (gitignored) and results/value/models.md
"""
from __future__ import annotations

import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rallychain.data import N_TYPES  # noqa: E402
from rallychain.splits import test_matches  # noqa: E402
from rallychain.value import ACTION, EXEC, IDS, STATE, design, load_value_table  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "value")
os.makedirs(OUT, exist_ok=True)
# Heavily regularised: the outcome is close to a coin flip, so flexible trees overfit
# (picked from 3 settings by CV log loss on the dev folds; see README).
P = dict(n_estimators=400, learning_rate=0.01, num_leaves=7, min_child_samples=500,
         subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, verbose=-1)
PI = dict(n_estimators=300, learning_rate=0.03, num_leaves=31, min_child_samples=80,
          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, verbose=-1)
CTX = ["ball_round", "set", "rally", "score_hitter", "score_opponent", "score_diff", "score_max"]


def oof_binary(d, cols, y, counterfactual=False, regression=False, y_by_fold=None):
    """y_by_fold[f] (optional) = training targets to use when fold f is held out."""
    pred = np.zeros(len(d))
    cf = np.full((len(d), N_TYPES), np.nan) if counterfactual else None
    X = design(d, cols)
    for f in range(5):
        tr, te = (d.fold != f).values, (d.fold == f).values
        yt = y if y_by_fold is None else y_by_fold[f]
        M = lgb.LGBMRegressor(**P) if regression else lgb.LGBMClassifier(**P)
        M.fit(X[tr], yt[tr])
        pr = (lambda Z: M.predict(Z)) if regression else (lambda Z: M.predict_proba(Z)[:, 1])
        pred[te] = pr(X[te])
        if counterfactual:
            Xt = X[te].copy()
            for a in range(N_TYPES):
                Xt["shot_id"] = pd.Categorical(np.full(te.sum(), a), categories=X.shot_id.cat.categories)
                cf[te, a] = pr(Xt)
    return pred, cf


def oof_policy(d, cols):
    """Behaviour policy pi(a | s): what elite players actually choose, 18 known types."""
    X = design(d, cols)
    known = (d.y < N_TYPES).values
    pi = np.zeros((len(d), N_TYPES))
    for f in range(5):
        tr, te = ((d.fold != f) & known).values, (d.fold == f).values
        M = lgb.LGBMClassifier(**PI).fit(X[tr], d.y.values[tr])
        pi[np.ix_(te, M.classes_)] = M.predict_proba(X[te])
    return pi


def nested_td(d, cols, y):
    """TD targets without leakage: when fold f is the outer test fold, the training rows' targets
    1 - V(s_{t+1}) come from V models that never saw fold f (nor the row's own fold)."""
    X = design(d, cols)
    nxt = d.next_idx.values
    out = {}
    for f in range(5):
        v = np.zeros(len(d))
        for g in range(5):
            if g == f:
                continue
            tr = (~d.fold.isin([f, g])).values
            te = (d.fold == g).values
            v[te] = lgb.LGBMClassifier(**P).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        out[f] = np.where(nxt >= 0, 1 - v[np.maximum(nxt, 0)], y)
    return out


def score(y, p, d):
    r = dict(logloss=log_loss(y, np.clip(p, 1e-4, 1 - 1e-4)), brier=brier_score_loss(y, p),
             auc=roc_auc_score(y, p))
    m = (d.to_end >= 2).values
    r["auc_2plus_from_end"] = roc_auc_score(y[m], p[m])
    return r


def main():
    t0 = time.time()
    d = load_value_table()
    assert not set(d.match) & test_matches(), "locked test matches must never enter the value models"
    y = d.win.values
    res, rows = {}, []

    # leak probe: can the *pattern of missing fields* alone predict the outcome?
    miss = d[STATE].isna().astype(int).add_prefix("na_")
    miss["fold"] = d.fold
    pm, _ = oof_binary(pd.concat([d[["fold", "to_end"]], miss.drop(columns="fold")], axis=1),
                       list(miss.columns.drop("fold")), y)
    rows.append(("leak probe: missing-field pattern only", score(y, pm, d)))

    specs = [
        ("V0 context (stroke no., score, set)", CTX, "v_ctx"),
        ("V state + player ids", STATE + IDS, "v_id"),
        ("V state (main)", STATE, "v"),
        ("Q state + shot type", STATE + ACTION, "q_type"),
        ("Q state + shot type + landing (execution)", STATE + ACTION + EXEC, "q_exec"),
    ]
    for name, cols, key in specs:
        p, cf = oof_binary(d, cols, y, counterfactual=(key == "q_type"))
        res[key] = p
        if cf is not None:
            res["q_type_cf"] = cf
        rows.append((name, score(y, p, d)))
        print(f"{name}: {rows[-1][1]}  ({time.time()-t0:.0f}s)", flush=True)

    # TD target: 1 - V(s_{t+1}) if the rally goes on, else the outcome
    v = res["v"]
    nxt = d.next_idx.values
    td = np.where(nxt >= 0, 1 - v[np.maximum(nxt, 0)], y)
    res["td"] = td
    res["dv"] = td - v  # win probability added by stroke t
    print("nested TD targets...", flush=True)
    tdf = nested_td(d, STATE, y)
    p, cf = oof_binary(d, STATE + ACTION, td, counterfactual=True, regression=True, y_by_fold=tdf)
    res["q_td"], res["q_td_cf"] = p, cf
    rows.append(("Q-TD state + shot type (target 1 - V(next))", score(y, np.clip(p, 0, 1), d)))
    print("pi...", flush=True)
    res["pi"] = oof_policy(d, STATE + IDS)

    keep = ["match", "fold", "rally_id", "set", "rally", "ball_round", "rally_len", "to_end",
            "is_last", "win", "y", "shot", "hitter", "opponent", "score_hitter", "score_opponent",
            "hit_height", "player_location_lat", "player_location_dep", "opponent_location_lat",
            "opponent_location_dep", "c_lat", "c_dep", "landing_lat", "landing_dep", "prev1", "prev2",
            "win_reason", "lose_reason", "next_idx"]
    pd.to_pickle(dict(d=d[keep].copy(), **res), os.path.join(OUT, "oof.pkl"))
    tab = pd.DataFrame({k: v for k, v in rows}).T.round(4)
    tab.to_csv(os.path.join(OUT, "models.csv"))
    print(tab.to_string())
    print(f"done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
