"""Canary check (every 10 accepted changes per goal, or by hand): fit a model on all 72 tuning
matches, score it on the 8 canary matches that no tuning run has seen, and compare with its CV
estimate. A canary much worse than CV means the hillclimb has been overfitting the folds.

    python scripts/eval/canary_check.py g1                 # the goal's incumbent
    python scripts/eval/canary_check.py g1 lgbm_contact --seeds 0 1 2

Flag rule: canary primary worse than the split-A CV mean by more than 2 x (fold SD x sqrt(14.4/8))
(fold SD rescaled from ~14.4-match folds to the 8 canary matches).
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
from rallychain.eval import ledger  # noqa: E402
from rallychain.eval.models import REGISTRY, goal_table  # noqa: E402
from rallychain.eval.scorers import spec  # noqa: E402
from rallychain.splits import assert_no_test  # noqa: E402
from run import score  # noqa: E402

_TABLES = {}


def canary_pred(goal, model, seed, threads):
    if model.startswith("blend_"):
        from blend import fit_weight, load, pool
        m1, m2 = model[len("blend_"):].split("+")
        o1, o2 = canary_pred(goal, m1, seed, threads), canary_pred(goal, m2, seed, threads)
        z1, z2 = load(m1, "A", seed), load(m2, "A", seed)
        w = fit_weight(z1["P"], z2["P"], z1["y"])  # weight from all 72 tuning matches' OOF
        return dict(o1, P=pool(o1["P"], o2["P"], w), land_err_m=o1.get("land_err_m", o2.get("land_err_m")))
    if goal not in _TABLES:
        _TABLES[goal] = goal_table(goal, "A", canary=True)
    d = _TABLES[goal]
    assert_no_test(d.match)
    o = REGISTRY[model].fit_predict(d, -1, seed, threads)
    o["fold"] = np.zeros(len(o["y"]), int)
    return {k: v for k, v in o.items() if v is not None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("goal"); ap.add_argument("model", nargs="?")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    model = a.model or ledger.incumbent(a.goal)
    g = spec()["goals"][a.goal]; prim = g["primary"]
    vals = [score(a.goal, canary_pred(a.goal, model, s, a.threads))["overall"] for s in a.seeds]
    canary = {k: float(np.mean([v[k] for v in vals])) for k in vals[0] if isinstance(vals[0][k], (int, float))}
    runs = ledger.runs(a.goal, model, "A")
    folds = np.mean([r["per_fold"][prim] for r in runs.values()], 0)
    cv_mean, tol = float(folds.mean()), float(2 * folds.std(ddof=1) * np.sqrt(14.4 / 8))
    worse = (canary[prim] - cv_mean) if g["lower_is_better"] else (cv_mean - canary[prim])
    flag = worse > tol
    ledger.append("canary", goal=a.goal, model=model, seeds=a.seeds, canary=canary, cv_mean=cv_mean,
                  tolerance=tol, flag=bool(flag))
    print(f"{a.goal} {model}: canary {prim} {canary[prim]:.4f} vs CV {cv_mean:.4f} (tol {tol:.4f}) "
          f"-> {'FLAG: possible overfit to the folds' if flag else 'ok'}")
    print({k: round(v, 4) for k, v in canary.items()})


if __name__ == "__main__":
    main()
