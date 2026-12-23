"""Where the video gap comes from: per-target NLL of the x̂ arm vs the labels_vf arm (same fields
available), grouped by what perception got right just before the target.

    python scripts/eval/xhat_gap_breakdown.py --xhat v0_52 --split A --seed 0
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from rallychain.data import TYPE2ID  # noqa: E402
from rallychain.eval.scorers import match_strokes  # noqa: E402
from rallychain.xhat_gap import label_table  # noqa: E402


def groups(lab, x):
    """Per label target: 'missed' (no x̂ hit within 3 frames), 'prev ok' (the last x̂ hit before it is
    the label stroke t-1 with the right hitter and type), 'prev type wrong', 'prev hit wrong'
    (the last x̂ hit before it is not stroke t-1: an extra hit, or t-1 missed)."""
    out = {}
    xg = {k: g.sort_values("frame") for k, g in x.groupby(["match", "set", "rally"])}
    for k, g in lab.groupby(["match", "set", "rally"], sort=False):
        p = xg.get(k, x.iloc[:0])
        pairs = match_strokes(list(p.frame), list(g.frame_num), 3)
        p2g = {i: j for i, j in pairs}
        gidx = set(p2g.values())
        for j, (li, row) in enumerate(g.iterrows()):
            if not row.is_target:
                continue
            if j not in gidx:
                out[li] = "missed"; continue
            i_t = next(i for i, jj in p2g.items() if jj == j)
            if i_t == 0:
                out[li] = "prev hit wrong"; continue
            jp = p2g.get(i_t - 1)
            if jp != j - 1:
                out[li] = "prev hit wrong"; continue
            pr, gr = p.iloc[i_t - 1], g.iloc[j - 1]
            ok = TYPE2ID.get(pr.type) == gr.y and pr.hitter == gr.hitter
            out[li] = "prev ok" if ok else "prev type wrong"
    return pd.Series(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xhat", default="v0_52"); ap.add_argument("--split", default="A")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--file", default=None, help="x̂ CSV (default results/xhat/xhat_<xhat>_<split>0.csv)")
    ap.add_argument("--arms", nargs="+", default=["labels", "labels_vf", "xhat"])
    ap.add_argument("--subset", default=None, help="x̂ CSV whose matches restrict the table")
    a = ap.parse_args()
    x = pd.read_csv(a.file or f"results/xhat/xhat_{a.xhat}_{a.split}0.csv")
    lab = label_table(a.split, x.match.unique())
    x = x[x.match.isin(set(lab.match))]
    grp = groups(lab, x)
    rows = []
    keep = set(pd.read_csv(a.subset, usecols=["match"]).match) if a.subset else None
    for arm in a.arms:
        o = np.load(f"results/oof/eval/g1/lgbm_fe5_tuned@{arm}_{a.xhat}/{a.split}_s{a.seed}.npz")
        nll = -np.log(np.clip(o["P"][np.arange(len(o["y"])), o["y"]], 1e-12, 1))
        top1 = o["P"].argmax(1) == o["y"]
        df = pd.DataFrame({"g": grp.reindex(o["idx"]).to_numpy(), "nll": nll, "top1": top1, "arm": arm,
                           "match": lab.match.reindex(o["idx"]).to_numpy()})
        if keep:
            df = df[df.match.isin(keep)]
        rows.append(df)
    D = pd.concat(rows)
    T = D.pivot_table(index="g", columns="arm", values=["nll", "top1"], aggfunc="mean")
    T["share"] = D[D.arm == "xhat"].g.value_counts(normalize=True)
    T["gap_nll_vs_vf"] = T[("nll", "xhat")] - T[("nll", "labels_vf")]
    T["gap_contrib"] = T.gap_nll_vs_vf * T.share
    print(T.round(3).to_string())
    os.makedirs("results/xhat_gap", exist_ok=True)
    tag = "_sub" + str(len(keep)) if keep else ""
    T.to_csv(f"results/xhat_gap/{a.xhat}_breakdown_{a.split}_s{a.seed}{tag}.csv")


if __name__ == "__main__":
    main()
