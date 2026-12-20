"""Canary check for the online adapter: lgbm_fe5 fit on all 72 tuning matches, scored on the 8
canary matches with and without the within-match adapter (params = the CV choice). Logs kind
"canary" for g1 and g5.

    python scripts/g5/canary.py --seeds 0 1 2
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from rallychain.eval import ledger  # noqa: E402
from rallychain.eval.models import REGISTRY, goal_table  # noqa: E402
from rallychain.eval.scorers import score_g1  # noqa: E402
from rallychain.splits import assert_no_test  # noqa: E402
from rallychain.tailor.adapt import nll_rows  # noqa: E402
from rallychain.tailor.evaluate import logits, online_full  # noqa: E402

PARAMS = (10.0, 30.0, 40.0)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    a = ap.parse_args()
    d = goal_table("g1", "A", canary=True); assert_no_test(d.match)
    prev = d.groupby("rally_id", sort=False).y.shift(1).fillna(-1).astype(int) + 1
    ro = d.groupby("match").rally_id.transform(lambda s: pd.factorize(s)[0])
    res = []
    for seed in a.seeds:
        o = REGISTRY["lgbm_fe5"].fit_predict(d, -1, seed, 4)
        idx, y = o["idx"], o["y"]
        meta = {"hitter": pd.factorize(d.hitter.loc[idx])[0], "match": d.match.loc[idx].to_numpy(),
                "prev": prev.loc[idx].to_numpy(), "rally_ord": ro.loc[idx].to_numpy()}
        L = logits(o["P"]); rows = np.ones(len(y), bool)
        Lt = L + online_full(L, y, meta, rows, *PARAMS)
        Pt = np.exp(Lt - Lt.max(1, keepdims=True)); Pt /= Pt.sum(1, keepdims=True)
        s0 = score_g1(o["P"], y, np.zeros(len(y), int))["overall"]; s1 = score_g1(Pt, y, np.zeros(len(y), int))["overall"]
        g = nll_rows(L, y) - nll_rows(Lt, y)
        pg = pd.Series(g).groupby(meta["hitter"]).mean()
        res.append((s0["nll"], s1["nll"], s1["top1"], s1["top3"], s1["ece"], (pg > 0).mean()))
        print(f"seed {seed}: shared {s0['nll']:.4f} -> tailored {s1['nll']:.4f} top1 {s1['top1']:.3f} "
              f"top3 {s1['top3']:.3f} ece {s1['ece']:.4f}; players gaining {(pg > 0).mean():.2f} of {len(pg)}", flush=True)
    r = np.mean(res, 0)
    ledger.append("canary", goal="g1", model="lgbm_fe5_n+online_ctx_hl", params=list(PARAMS),
                  canary={"nll_shared": r[0], "nll": r[1], "top1": r[2], "top3": r[3], "ece": r[4]},
                  seeds=a.seeds, note="online adapter on lgbm_fe5 fit on 72; canary gain vs shared")
    ledger.append("canary", goal="g5", model="lgbm_fe5_n+online_ctx_hl", params=list(PARAMS),
                  canary={"mean_row_gain": r[0] - r[1], "frac_players_gain": r[5]}, seeds=a.seeds)
    print("mean", np.round(r, 4))


if __name__ == "__main__":
    main()
