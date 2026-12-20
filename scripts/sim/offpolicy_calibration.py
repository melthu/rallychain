"""Is the rally-end model still right for shots pros seldom play in a given state?

The greedy best-shot policy plays push and smash far more than pros. Its simulated gain rests on
P(winner / error | shot, state) for those choices. Held-out real strokes where the shot actually
played had LOW next-shot probability are the closest real evidence: if the end model's predicted
winner / error rates match what happened there, the simulator is not flattering unusual choices
(at least where they were tried). Out-of-fold on the 72 tuning matches, split A, seed 0 (uses the
cached fold models of scripts/sim/eval_sim.py).

    python scripts/sim/offpolicy_calibration.py
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from rallychain.data import N_TYPES, SHOT_TYPES  # noqa: E402
from rallychain.sim.end_model import end_table  # noqa: E402
from rallychain.sim.simulator import FoldModels  # noqa: E402
from rallychain.splits import N_FOLDS  # noqa: E402
from rallychain.tasks import dev_strokes  # noqa: E402

d = end_table(dev_strokes("A"))
rows = []
for f in range(N_FOLDS):
    M = FoldModels(d, f, seed=0, threads=2, cache_key="A")
    te = np.flatnonzero(((d.fold == f) & d.is_end_target & (d.ball_round >= 2)).to_numpy())
    P = M.g1.predict(M.X_real.iloc[te])
    PO = M.end.predict(M.XE_real.iloc[te])
    y, o = d.y.to_numpy()[te], d.o.to_numpy()[te]
    rows.append(pd.DataFrame({"fold": f, "shot": y, "prop": P[np.arange(len(te)), y], "o": o,
                              "p_win": PO[:, 1], "p_err": PO[:, 2] + PO[:, 3]}))
    print("fold", f, flush=True)
r = pd.concat(rows, ignore_index=True)
r["won_now"], r["err_now"] = (r.o == 1).astype(float), (r.o >= 2).astype(float)
r["prop_bin"] = pd.cut(r.prop, [0, .05, .1, .2, .4, 1.0])


def table(x):
    g = x.groupby("prop_bin", observed=True)
    t = pd.DataFrame({"n": g.size(), "pred_winner": g.p_win.mean(), "real_winner": g.won_now.mean(),
                      "pred_error": g.p_err.mean(), "real_error": g.err_now.mean()})
    t["winner_gap_pts"] = 100 * (t.pred_winner - t.real_winner)
    t["error_gap_pts"] = 100 * (t.pred_error - t.real_error)
    return t


out = []
for name, ids in [("all shots", range(N_TYPES)), ("push", [5]), ("smash", [14]), ("net kill", [6]),
                  ("push+smash+net kill+drive", [5, 14, 6, 9])]:
    t = table(r[r.shot.isin(ids)]).reset_index()
    t.insert(0, "shots", name)
    out.append(t)
out = pd.concat(out)
os.makedirs("results/sim", exist_ok=True)
out.round(4).to_csv("results/sim/offpolicy_calibration.csv", index=False)
print(out.round(3).to_string(index=False))
