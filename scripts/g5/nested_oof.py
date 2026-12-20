"""Nested out-of-fold predictions of the shared next-shot model, for fitting per-player adapters.

For each outer fold k: the outer model (trained on folds != k) predicts fold k (the scored rows),
and for each inner fold j != k a model trained on folds not in {k, j} predicts fold j. The inner
predictions are what an adapter for outer fold k may be fit on: they are out-of-sample for every
training match and never touch fold k.

    python scripts/g5/nested_oof.py --split A --seed 0 --jobs 2 --threads 2

Writes results/oof/g5/<model>/<split>_s<seed>.npz with idx, y, P_outer (N,18), P_inner (5,N,18)
(P_inner[k] = NaN on fold k), fold.
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

FE5 = ("frame", "rally", "memory", "memory2", "tempo")
_G = {}


def _init(split):
    from rallychain.eval.models import goal_table
    from rallychain.lgbm_fe import build_fe
    d = goal_table("g1", split)
    tgt = d[d.is_target]
    _G["X"] = build_fe(d, FE5, "contact", 3).loc[tgt.index]
    _G["y"], _G["fold"], _G["match"] = tgt.y.to_numpy(), tgt.fold.to_numpy(), tgt.match.to_numpy()
    _G["idx"] = tgt.index.to_numpy()


def _fit(args):
    """Train on folds not in `drop`, predict fold `pred`."""
    drop, pred, seed, threads = args
    import lightgbm as lgb
    from rallychain.lgbm_features import PARAMS, REG
    X, y, fold, matches = _G["X"], _G["y"], _G["fold"], _G["match"]
    prm = dict(PARAMS, **REG, seed=seed, num_threads=threads)
    tr = ~np.isin(fold, drop)
    tm = np.unique(matches[tr])
    rng = np.random.default_rng(1000 + 10 * pred + min(drop))
    es = np.isin(matches, rng.choice(tm, max(1, len(tm) // 10), replace=False)) & tr
    fit = tr & ~es
    b = lgb.train(prm, lgb.Dataset(X[fit], y[fit]), 4000, valid_sets=[lgb.Dataset(X[es], y[es])],
                  callbacks=[lgb.early_stopping(50, verbose=False)])
    te = fold == pred
    return drop, pred, b.predict(X[te], num_iteration=b.best_iteration)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="A"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=2); ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    _init(a.split)
    N = len(_G["y"]); fold = _G["fold"]
    P_outer = np.full((N, 18), np.nan); P_inner = np.full((5, N, 18), np.nan)
    tasks = [((k,), k, a.seed, a.threads) for k in range(5)]
    tasks += [((k, j), j, a.seed, a.threads) for k in range(5) for j in range(5) if j != k]
    t0 = time.time()
    with ProcessPoolExecutor(a.jobs, initializer=_init, initargs=(a.split,)) as ex:
        for drop, pred, P in ex.map(_fit, tasks):
            if len(drop) == 1:
                P_outer[fold == pred] = P
            else:
                P_inner[drop[0], fold == pred] = P
            print(f"{a.split} s{a.seed} drop {drop} -> {pred} ({time.time() - t0:.0f}s)", flush=True)
    out = f"results/oof/g5/lgbm_fe5/{a.split}_s{a.seed}.npz"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, idx=_G["idx"], y=_G["y"], fold=fold, P_outer=P_outer, P_inner=P_inner)
    print("wrote", out)


if __name__ == "__main__":
    main()
