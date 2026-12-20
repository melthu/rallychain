"""G1: the within-match online adapter (rallychain/tailor, goal-5 thread) on top of a BLEND of two
logged G1 models, logged as a G1 run.

    python scripts/eval/adapt_blend.py nn_C_memory_xs lgbm_fe5 --splits A B --seeds 0 1 2

For split S, seed s: per fold k, the pooling weight is fit on the other four folds only (as in
blend.py); then the online adapter is applied causally (earlier rallies of the same match only)
with FIXED params (lam 10, lam_ctx 30, half-life 40 rallies: what the goal-5 thread's inner CV picked
on 9 of 10 fold/splits). No parameter is fit on fold k, so the result is honest.
--order adapt_then_blend applies the adapter to m2 first and pools after.
"""
import argparse
import os
import sys

import numpy as np
from scipy.special import logsumexp

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
from blend import fit_weight, load, pool  # noqa: E402
from rallychain.eval import ledger  # noqa: E402
from rallychain.eval.scorers import check_gates, score_g1  # noqa: E402
from rallychain.tailor.evaluate import load_meta, online_full  # noqa: E402
from run import oof_path  # noqa: E402

PRM = (10.0, 30.0, 40.0)


def adapt(P, y, meta, rows):
    L = np.log(np.clip(P, 1e-12, 1))
    Lt = L + online_full(L, y, meta, rows, *PRM)
    return np.exp(Lt - logsumexp(Lt, 1, keepdims=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("m1"); ap.add_argument("m2")
    ap.add_argument("--splits", nargs="+", default=["A"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--order", default="blend_then_adapt", choices=["blend_then_adapt", "adapt_then_blend"])
    ap.add_argument("--solo", action="store_true", help="adapter on m2 alone (no blend), as a reference")
    a = ap.parse_args()
    tag = "online" if a.order == "blend_then_adapt" else "online_pre"
    name = f"{tag}+{a.m2}" if a.solo else f"{tag}+blend_{a.m1}+{a.m2}"
    for split in a.splits:
        meta = load_meta(split)
        o = np.argsort(meta["idx"]); meta = {k: (v[o] if isinstance(v, np.ndarray) and len(v) == len(o) else v)
                                              for k, v in meta.items()}
        for seed in a.seeds:
            z2 = load(a.m2, split, seed)
            z1 = z2 if a.solo else load(a.m1, split, seed)
            assert (z1["idx"] == meta["idx"]).all() and (z2["idx"] == meta["idx"]).all()
            y, fold = z2["y"], z2["fold"]
            P = np.zeros_like(z2["P"]); ws = []
            allr = np.ones(len(y), bool)
            P1 = z1["P"]
            P2 = adapt(z2["P"], y, meta, allr) if a.order == "adapt_then_blend" else z2["P"]
            for f in np.unique(fold):
                tr, te = fold != f, fold == f
                w = 0.0 if a.solo else fit_weight(P1[tr], P2[tr], y[tr]); ws.append(w)
                P[te] = pool(P1[te], P2[te], w)
            if a.order == "blend_then_adapt":
                P = adapt(P, y, meta, allr)
            le = z1.get("land_err_m", z2.get("land_err_m"))
            s = score_g1(P, y, fold, le)
            np.savez_compressed(oof_path("g1", name, split, seed), idx=z2["idx"], y=y, fold=fold, P=P,
                                **({"land_err_m": le} if le is not None else {}))
            cx = 2.1 if a.solo else 2.1 + 3.4
            rec = ledger.append("run", goal="g1", model=name, split=split, seed=seed, overall=s["overall"],
                                per_fold=s["per_fold"], gates=check_gates("g1", s["overall"]), complexity=cx,
                                weights=ws, adapter_params=list(PRM), oof=oof_path("g1", name, split, seed),
                                note="scripts/eval/adapt_blend.py (hgckix)")
            print(rec["id"], name, split, seed, {k: round(v, 4) for k, v in s["overall"].items() if isinstance(v, float)}, ws, flush=True)


if __name__ == "__main__":
    main()
