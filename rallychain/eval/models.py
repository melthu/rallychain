"""Model adapters: the one thing a new model must provide to enter the harness.

    fit_predict(d, test_fold, seed, threads) -> dict

d is a goal's table for one split with a `fold` column; the adapter trains on rows with
fold != test_fold (it may hold out part of them for early stopping) and predicts rows with
fold == test_fold. The canary check calls the same function with the 8 canary matches as
fold -1, so every registered model gets a canary check for free.

Returned keys: "idx" (row ids in d), "y", and the goal's prediction ("P" for G1, "p" for G2),
optionally "land_err_m" (G1).
`complexity` is a rough size used only to break ties (simpler wins); keep it comparable within a goal.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REGISTRY: dict[str, "Model"] = {}


class Model:
    def __init__(self, name, goal, fn, complexity, note=""):
        self.name, self.goal, self.fn, self.complexity, self.note = name, goal, fn, complexity, note
        REGISTRY[name] = self

    def fit_predict(self, d, test_fold, seed, threads=4):
        return self.fn(d, test_fold, seed, threads)


def _inner_es(matches_tr, test_fold):
    """Same inner early-stopping split as run_lgbm.py / run_nn.py: ~10% of training matches."""
    tm = np.unique(matches_tr)
    rng = np.random.default_rng(test_fold if test_fold >= 0 else 1000)
    return set(rng.choice(tm, max(1, len(tm) // 10), replace=False))


# ---------- G1 ----------

def _lgbm_contact(d, test_fold, seed, threads):
    import lightgbm as lgb
    from rallychain.data import N_TYPES
    from rallychain.lgbm_features import PARAMS, REG, build
    params = dict(PARAMS, **REG, seed=seed, num_threads=threads)
    tgt = d[d.is_target]
    X = build(d, "contact").loc[tgt.index]
    y, fold, matches = tgt.y.to_numpy(), tgt.fold.to_numpy(), tgt.match.to_numpy()
    tr, te = fold != test_fold, fold == test_fold
    es = np.isin(matches, list(_inner_es(matches[tr], test_fold))) & tr
    fit = tr & ~es
    b = lgb.train(params, lgb.Dataset(X[fit], y[fit]), 2000, valid_sets=[lgb.Dataset(X[es], y[es])],
                  callbacks=[lgb.early_stopping(50, verbose=False)])
    P = b.predict(X[te], num_iteration=b.best_iteration)
    assert P.shape[1] == N_TYPES
    return {"idx": tgt.index.to_numpy()[te], "y": y[te], "P": P}


_NN_CACHE: dict = {}


def _nn(config):
    def fn(d, test_fold, seed, threads):
        import torch
        sys.path.insert(0, os.path.join(ROOT, "scripts"))
        import run_nn  # noqa: E402
        from rallychain.nn.seq import build_rallies
        torch.set_num_threads(threads)
        key = (id(d), len(d))
        if key not in _NN_CACHE:
            _NN_CACHE.clear()
            rs = build_rallies(d)
            mids = {}
            for r in rs:
                if r.match not in mids:
                    mids[r.match] = (len(mids), sorted(set(r.hitter) | set(r.opponent))[0])
            _NN_CACHE[key] = (rs, mids)
        rs, mids = _NN_CACHE[key]
        g, *_ = run_nn.run_fold(run_nn.CONFIGS[config], rs, test_fold, seed, mids)
        lk = ~np.isnan(g["land_true"][:, 0])
        err = np.full(len(g["y"]), np.nan)
        err[lk] = run_nn.land_err(g["land_mean"][lk], g["land_true"][lk]) / 100.0
        return {"idx": g["idx"], "y": g["y"], "P": g["P"], "land_err_m": err}
    return fn


# ---------- G2 ----------

def _value_lgbm(d, test_fold, seed, threads):
    import lightgbm as lgb
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from run_value import P as VP  # noqa: E402
    from rallychain.value import STATE, design
    X = design(d, STATE)
    tr, te = (d.fold != test_fold).to_numpy(), (d.fold == test_fold).to_numpy()
    M = lgb.LGBMClassifier(**VP, random_state=seed, n_jobs=threads).fit(X[tr], d.win.to_numpy()[tr])
    return {"idx": d.index.to_numpy()[te], "y": d.win.to_numpy()[te], "p": M.predict_proba(X[te])[:, 1],
            "to_end": d.to_end.to_numpy()[te]}


Model("lgbm_contact", "g1", _lgbm_contact, complexity=1,
      note="LightGBM on raw fields of strokes <= t + contact positions (run_lgbm.py contact+reg)")
Model("nn_C_memory", "g1", _nn("C_memory"), complexity=3,
      note="Transformer + match memory (run_nn.py C_memory)")
Model("value_lgbm", "g2", _value_lgbm, complexity=1,
      note="V(state) LightGBM, no player ids (run_value.py 'V state (main)')")
# Composite (blend) models are built from logged runs by scripts/eval/blend.py; their complexity:
COMPOSITE_COMPLEXITY = {"blend_nn_C_memory+lgbm_contact": 4}


# ---------- goal tables ----------

def goal_table(goal: str, split: str | None = None, canary: bool = False) -> pd.DataFrame:
    """The rows a goal is scored on, with folds of `split`. canary=True appends the 8 canary
    matches as fold -1 (only for the canary check)."""
    from rallychain.tasks import canary_strokes, dev_strokes
    d = dev_strokes(split)
    if canary:
        d = pd.concat([d, canary_strokes()], ignore_index=True)
    if goal == "g1":
        return d
    if goal == "g2":
        from rallychain.value import load_value_table
        return load_value_table(d)
    raise NotImplementedError(f"{goal}: no model in the harness yet (scorer + interface only)")
