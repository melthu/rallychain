"""Everything the "who's winning" models read, in one file: the live 3D rally, the finished flights and who won each rally.

    python scripts/eval/win_prep.py --file X.csv --live live.npz --out PREP.pkl

X.csv must be free of what the tracker sees ahead (scripts/eval/end_refit.py) and live.npz come from it (track_live.py).
Moments scored: every ShuttleSet stroke of a rally with a known winner, at the last 0.1 s step at least 0.09 s before the
stroke's label frame. The players' court sides come from ShuttleSet: they only say whose chance is meant.
"""
import argparse
import os
import pickle
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.dirname(os.path.abspath(__file__))]
os.chdir(ROOT)
import rally_next  # noqa: E402
from rallychain.tasks import dev_strokes  # noqa: E402
from rallychain.value import NET, load_value_table  # noqa: E402

LIVE = ["hit", "since", "frame", "feet", "body", "shuttle", "seen", "sight"]


def main():
    ap = argparse.ArgumentParser()
    for k in ("file", "live", "out"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args(); D, _ = rally_next.load(a); z = np.load(a.live); L = {k: z[k] for k in z.files}; X, st, en = D["x"], D["st"], D["stop"]
    d = dev_strokes("A"); d = load_value_table(d[d.match.isin(set(X.match))]); near = np.where(d.player_location_cy.fillna(d.hit_cy) > NET, 1, -1); is_a = np.where(d.player == "A", 1, -1)
    d["far"] = pd.Series(near * is_a, d.index).groupby(d.rally_id).transform("sum") * is_a < 0
    where = {(L["matches"][L["match"][s]], L["set"][s], L["rally"][s]): r for r, s in enumerate(st)}; d["R"] = [where.get(k, -1) for k in zip(d.match, d.set, d.rally)]
    fps = d.match.map(X.groupby("match").fps.first()).to_numpy(float); step = np.full(len(d), -1)
    for i, (r, lf, rate) in enumerate(zip(d.R, d.frame_num.to_numpy(float), fps)):
        if r >= 0:
            s = np.arange(st[r], en[r]); u = s[(lf - L["frame"][s]) / rate >= 0.09]; step[i] = u[-1] if len(u) else -1
    d["step"] = step; won = np.full(len(st), -1); q = d[d.R >= 0]; won[q.R] = np.where(q.far, 1 - q.win, q.win)
    out = dict(d=d, view=D["view"], st=st, en=en, X=X, ends=D["ends"], rally_match=D["rally_match"], near_won=won, fold=d.groupby("match").fold.first().to_dict(), **{k: L[k] for k in LIVE})
    pickle.dump(out, open(a.out, "wb"), protocol=5); h = L["hit"][np.maximum(step, 0)]; ok = (step >= 0) & (h >= 0) & (d.ball_round > 1).to_numpy()
    print(f"{len(d)} strokes, {d.rally_id.nunique()} rallies, {d.match.nunique()} matches; no step before the hit {(step < 0).mean():.4f}; last hit found by the other player {((X.side == 'far').to_numpy()[h] != d.far.to_numpy())[ok].mean():.3f}")


if __name__ == "__main__":
    main()
