"""Composite G1 model: log-linear pool of two logged models (the old 'D' = C memory + LightGBM).

    python scripts/eval/blend.py nn_C_memory lgbm_contact --splits A B --seeds 0 1 2

For seed s on split S it pools the two models' seed-s out-of-fold predictions. The weight for fold f
is fit (NLL grid) on the other four folds only, so no prediction is scored by a weight that saw it.
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
from rallychain.eval import ledger  # noqa: E402
from rallychain.eval.models import COMPOSITE_COMPLEXITY  # noqa: E402
from rallychain.eval.scorers import check_gates, score_g1  # noqa: E402
from run import oof_path  # noqa: E402

GRID = np.linspace(0, 1, 21)


def pool(P1, P2, a):
    L = a * np.log(np.clip(P1, 1e-9, 1)) + (1 - a) * np.log(np.clip(P2, 1e-9, 1))
    L -= L.max(1, keepdims=True); E = np.exp(L)
    return E / E.sum(1, keepdims=True)


def nll(P, y):
    return -np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1)).mean()


def load(model, split, seed):
    z = dict(np.load(oof_path("g1", model, split, seed)))
    o = np.argsort(z["idx"])
    return {k: v[o] for k, v in z.items()}


def fit_weight(P1, P2, y):
    return float(GRID[np.argmin([nll(pool(P1, P2, g), y) for g in GRID])])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("m1"); ap.add_argument("m2")
    ap.add_argument("--splits", nargs="+", default=["A"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    a = ap.parse_args()
    name = f"blend_{a.m1}+{a.m2}"
    for split in a.splits:
        for seed in a.seeds:
            z1, z2 = load(a.m1, split, seed), load(a.m2, split, seed)
            assert (z1["idx"] == z2["idx"]).all() and (z1["y"] == z2["y"]).all()
            y, fold = z1["y"], z1["fold"]
            P = np.zeros_like(z1["P"]); ws = []
            for f in np.unique(fold):
                tr, te = fold != f, fold == f
                w = fit_weight(z1["P"][tr], z2["P"][tr], y[tr]); ws.append(w)
                P[te] = pool(z1["P"][te], z2["P"][te], w)
            le = z1.get("land_err_m", z2.get("land_err_m"))  # landing comes from whichever has it
            s = score_g1(P, y, fold, le)
            np.savez_compressed(oof_path("g1", name, split, seed), idx=z1["idx"], y=y, fold=fold, P=P,
                                **({"land_err_m": le} if le is not None else {}))
            rec = ledger.append("run", goal="g1", model=name, split=split, seed=seed, overall=s["overall"],
                                per_fold=s["per_fold"], gates=check_gates("g1", s["overall"]),
                                complexity=COMPOSITE_COMPLEXITY.get(name), weights=ws,
                                oof=oof_path("g1", name, split, seed),
                                parts=[ledger.runs("g1", m, split)[seed]["id"] for m in (a.m1, a.m2)])
            print(rec["id"], split, seed, {k: round(v, 4) for k, v in s["overall"].items() if isinstance(v, float)}, ws)


if __name__ == "__main__":
    main()
