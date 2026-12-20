"""G1 landing gate, end to end: one landing point per stroke from a logged G1 model's P(type) and a
neural model's per-type landing mixtures (land_mix in its OOF file), logged as a G1 run.

    python scripts/eval/landing_point.py online+blend_nn_C_memory_xs+lgbm_fe5_tuned nn_C_memory_xs \
        --splits A B --seeds 0 1 2

Point = the spot with the largest predicted chance of the shuttle landing within r metres of it
(rallychain/landing.max_coverage). r is picked per fold from a small grid on the OTHER four folds
(lowest median error), so the scored fold never chooses its own r. The run is logged under
'<type model>|land=<mix model>' with the type model's P (same NLL) and the new land_err_m.
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
from blend import load  # noqa: E402
from rallychain import landing as L  # noqa: E402
from rallychain.eval import ledger  # noqa: E402
from rallychain.eval.scorers import check_gates, score_g1  # noqa: E402
from run import oof_path  # noqa: E402

GRID = [1.6, 1.8, 2.0, 2.2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("type_model"); ap.add_argument("mix_model")
    ap.add_argument("--splits", nargs="+", default=["A"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    a = ap.parse_args()
    name = f"{a.type_model}|land={a.mix_model}"
    for split in a.splits:
        for seed in a.seeds:
            zt, zm = load(a.type_model, split, seed), load(a.mix_model, split, seed)
            assert (zt["idx"] == zm["idx"]).all() and "land_mix" in zm, "mix model OOF lacks land_mix"
            P, y, fold, mix, lt = zt["P"], zt["y"], zt["fold"], zm["land_mix"], zm["land_true"]
            k = ~np.isnan(lt[:, 0])
            E = {}
            for r in GRID:
                e = np.full(len(y), np.nan)
                b, _ = L.max_coverage(P[k], mix[k], r_m=r, S=384, n_cand=32, rng=np.random.default_rng(seed))
                e[k] = L.err_m(b, lt[k]); E[r] = e
                print(split, seed, "r", r, round(float(np.nanmedian(e)), 3), flush=True)
            err = np.full(len(y), np.nan); rs = []
            for f in np.unique(fold):
                tr, te = fold != f, fold == f
                r = min(GRID, key=lambda g: np.nanmedian(E[g][tr])); rs.append(r)
                err[te] = E[r][te]
            s = score_g1(P, y, fold, err)
            np.savez_compressed(oof_path("g1", name, split, seed), idx=zt["idx"], y=y, fold=fold, P=P, land_err_m=err)
            rec = ledger.append("run", goal="g1", model=name, split=split, seed=seed, overall=s["overall"],
                                per_fold=s["per_fold"], gates=check_gates("g1", s["overall"]), radius_per_fold=rs,
                                oof=oof_path("g1", name, split, seed), note="scripts/eval/landing_point.py (hgckix)")
            print(rec["id"], name, split, seed, {k_: round(v, 4) for k_, v in s["overall"].items() if isinstance(v, float)}, rs, flush=True)


if __name__ == "__main__":
    main()
