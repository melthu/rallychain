"""Mix "who's winning" forecasts with weights learned on the other folds' held-out forecasts.

    python scripts/eval/win_stack.py --prep PREP.pkl --dir DIR --runs probe_s0 3d_s0 [--score] [--soft] --name NAME

Logistic regression, no intercept, on each run's log odds; --score adds the score before the rally (the lead, and the
lead relative to points played); --soft adds each log odds times itself in size, so weak and strong leans can shrink differently.
For fold f the weights come from the other four folds only.
"""
import argparse
import os
import pickle
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from win_score import read  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--prep", required=True); ap.add_argument("--dir", required=True); ap.add_argument("--net-dir", default="/tmp/rallywin"); ap.add_argument("--runs", nargs="*", default=[]); ap.add_argument("--score", action="store_true"); ap.add_argument("--soft", action="store_true"); ap.add_argument("--name", required=True)
    a = ap.parse_args(); d = pickle.load(open(a.prep, "rb"))["d"]; Z = [np.log(p / (1 - p)) for p in (np.clip(read(n, a, d), 1e-3, 1 - 1e-3) for n in a.runs)]; F = list(Z)
    if a.soft:
        F += [z * np.abs(z) for z in Z]
    if a.score:
        F += [d.score_diff.to_numpy() / 5, d.score_diff.to_numpy() / (5 + d.score_hitter + d.score_opponent).to_numpy()]
    F, y, fold, p, W = np.nan_to_num(np.stack(F, 1).astype(float)), d.win.to_numpy(), d.fold.to_numpy(), np.zeros(len(d)), []
    for f in np.unique(fold):
        m = LogisticRegression(fit_intercept=False).fit(F[fold != f], y[fold != f]); p[fold == f] = m.predict_proba(F[fold == f])[:, 1]; W.append(m.coef_[0])
    np.savez_compressed(f"{a.dir}/{a.name}.npz", p=p); print(a.name, "weights", np.mean(W, 0).round(2))


if __name__ == "__main__":
    main()
