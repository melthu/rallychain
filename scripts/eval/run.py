"""Score a registered model on a goal: every split x seed x fold, logged to results/ledger.jsonl.

    python scripts/eval/run.py g1 lgbm_contact --splits A B --seeds 0 1 2
    python scripts/eval/run.py g1 nn_C_memory --splits A --seeds 0 --threads 2

Out-of-fold predictions go to results/oof/eval/<goal>/<model>/<split>_s<seed>.npz (gitignored).
"""
import argparse
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from rallychain.eval import ledger  # noqa: E402
from rallychain.eval.models import REGISTRY, goal_table  # noqa: E402
from rallychain.eval.scorers import SCORERS, check_gates  # noqa: E402
from rallychain.splits import N_FOLDS, assert_no_canary, assert_no_test  # noqa: E402

PRED = {"g1": "P", "g2": "p"}


def score(goal, out):
    if goal == "g1":
        return SCORERS[goal](out["P"], out["y"], out["fold"], out.get("land_err_m"))
    if goal == "g1b":
        return SCORERS[goal](out["P"], out["y"], out["fold"])
    return SCORERS[goal](out["p"], out["y"], out["fold"], to_end=out.get("to_end"))


def oof_path(goal, model, split, seed):
    p = f"results/oof/eval/{goal}/{model}/{split}_s{seed}.npz"
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("goal"); ap.add_argument("model")
    ap.add_argument("--splits", nargs="+", default=["A"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    m = REGISTRY[a.model]
    assert m.goal == a.goal
    for split in a.splits:
        d = goal_table(a.goal, split)
        assert_no_test(d.match); assert_no_canary(d.match)
        for seed in a.seeds:
            t0 = time.time(); parts = []
            for f in range(N_FOLDS):
                o = m.fit_predict(d, f, seed, a.threads)
                o["fold"] = np.full(len(o["y"]), f); parts.append(o)
                print(f"{a.goal} {a.model} split {split} seed {seed} fold {f} ({time.time() - t0:.0f}s)", flush=True)
            out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
            s = score(a.goal, out)
            np.savez_compressed(oof_path(a.goal, a.model, split, seed), **out)
            rec = ledger.append("run", goal=a.goal, model=a.model, split=split, seed=seed,
                                overall=s["overall"], per_fold=s["per_fold"],
                                gates=check_gates(a.goal, s["overall"]), complexity=m.complexity,
                                oof=oof_path(a.goal, a.model, split, seed), secs=round(time.time() - t0),
                                note=a.note)
            o = s["overall"]
            print(f"-> {rec['id']} " + " ".join(f"{k} {v:.4f}" for k, v in o.items() if isinstance(v, float)), flush=True)


if __name__ == "__main__":
    main()
