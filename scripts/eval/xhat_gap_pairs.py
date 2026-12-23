"""Which wrong previous-stroke types cost next shot: targets whose previous video stroke was the right hit
and hitter but the wrong type, split by the (video type, label type) confusion. Per-target NLL gap of an
x̂ arm vs labels_vf, from logged OOFs (no retraining).

    python scripts/eval/xhat_gap_pairs.py --xhat wxtfx_69 --file A=<csv> --arm xhat3d
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from rallychain.data import SHOT_TYPES, TYPE2ID  # noqa: E402
from rallychain.eval.scorers import match_strokes  # noqa: E402
from rallychain.xhat_gap import label_table  # noqa: E402

CLOSE = {"push / lift": {"push", "lift"}, "smash / half smash": {"smash", "half smash"},
         "net / short return": {"net", "short return"}, "drop / passive drop": {"drop", "passive drop"}}
NETX = {"net", "cross net"}


def prev_types(lab, x):
    """lab target index -> (video type, label type) of stroke t-1, for targets whose previous video hit is
    stroke t-1 with the right hitter but another type."""
    out = {}
    xg = {k: g.sort_values("frame") for k, g in x.groupby(["match", "set", "rally"])}
    for k, g in lab.groupby(["match", "set", "rally"], sort=False):
        p = xg.get(k)
        if p is None:
            continue
        p2g = dict(match_strokes(list(p.frame), list(g.frame_num), 3))
        g2p = {j: i for i, j in p2g.items()}
        for j, (li, row) in enumerate(g.iterrows()):
            if not row.is_target or j not in g2p or g2p[j] == 0:
                continue
            i = g2p[j]
            if p2g.get(i - 1) != j - 1:
                continue
            pr, gr = p.iloc[i - 1], g.iloc[j - 1]
            if pr.hitter == gr.hitter and TYPE2ID.get(pr.type) != gr.y:
                out[li] = (pr.type, SHOT_TYPES[gr.y] if gr.y < len(SHOT_TYPES) else "unknown")
    return out


def bucket(a, b):
    for name, s in CLOSE.items():
        if {a, b} == s:
            return name
    if {a, b} == NETX:
        return "net / cross net"
    if b == "unknown":
        return "label unknown"
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xhat", required=True); ap.add_argument("--file", required=True)
    ap.add_argument("--split", default="A"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arm", default="xhat3d")
    a = ap.parse_args()
    x = pd.read_csv(a.file.split("=", 1)[-1])
    lab = label_table(a.split, x.match.unique())
    x = x[x.match.isin(set(lab.match))]
    pt = prev_types(lab, x)

    def nll(arm):
        o = np.load(f"results/oof/eval/g1/lgbm_fe5_tuned@{arm}_{a.xhat}/{a.split}_s{a.seed}.npz")
        return pd.Series(-np.log(np.clip(o["P"][np.arange(len(o["y"])), o["y"]], 1e-12, 1)), index=o["idx"])
    gap = nll(a.arm) - nll("labels_vf").reindex(nll(a.arm).index)
    n, total = len(gap), gap.mean()
    rows = [dict(bucket=bucket(*pt[i]), pair=" -> ".join(pt[i]), gap=gap[i]) for i in pt if i in gap.index]
    D = pd.DataFrame(rows)
    T = D.groupby("bucket").gap.agg(["size", "mean"]).rename(columns={"size": "n", "mean": "gap_per_target"})
    T["share_of_targets"] = T.n / n
    T["contrib"] = T.gap_per_target * T.share_of_targets
    T["frac_of_total_gap"] = T.contrib / total
    print(f"targets {n}, total gap {total:.4f}, wrong-previous-type targets {len(D)} ({len(D) / n:.1%}), "
          f"their gap {D.gap.mean():.3f}")
    print(T.sort_values("contrib", ascending=False).round(4).to_string())
    P = D.groupby("pair").gap.agg(["size", "mean"]).sort_values("size", ascending=False).head(15)
    print(P.round(3).to_string())
    os.makedirs("results/xhat_gap", exist_ok=True)
    T.to_csv(f"results/xhat_gap/{a.xhat}_{a.arm}_pairs_{a.split}_s{a.seed}.csv")


if __name__ == "__main__":
    main()
