"""Do the "who's winning" inputs change when everything after the moment is scrambled?

    python scripts/eval/win_check.py --prep PREP.pkl

One moment per rally. Every later step of that rally's live track is overwritten with steps of other rallies, and the flight in the air
and all later strokes with other strokes. Both input sets must stay the same: the tree table, and the network's tokens up to
the moment (whose attention looks back only; checked by running it on the changed tokens).
"""
import argparse
import os
import pickle
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from rallychain.flight.rally_net import RallyNet  # noqa: E402
from rallychain.flight.rally_state import state  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--prep", required=True); a = ap.parse_args(); Z = pickle.load(open(a.prep, "rb")); d = Z["d"]; rng = np.random.default_rng(0)
    q = d[d.step >= 0].groupby("R").sample(1, random_state=0); s, far = q.step.to_numpy(), q.far.to_numpy(); A = state(Z, s, far); X = Z["X"].copy(); rid = X.rally_id.to_numpy(); C = dict(Z, X=X, **{k: Z[k].copy() for k in ("feet", "body", "shuttle", "sight", "since", "seen", "hit")})
    cols = [c for c in X if c.startswith("f3_") or c in ("u", "d", "z", "logv", "elev", "azim", "end_x", "end_past", "end_z", "usable", "frame")]; V = {c: X[c].to_numpy(copy=True) for c in cols}
    for r, i in zip(q.R, s):
        j = np.arange(i + 1, Z["en"][r]); h = Z["hit"][i]
        for k in ("feet", "body", "shuttle", "sight", "since", "seen", "hit"):
            C[k][j] = Z[k][rng.integers(0, len(Z[k]), len(j))]
        m = h
        while 0 <= m < len(X) and rid[m] == rid[h]:
            for c in cols:
                if c != "frame" or m > h:
                    V[c][m] = V[c][rng.integers(0, len(X))]
            m += 1
    for c in cols:
        X[c] = V[c]
    B = state(C, s, far); n = int((~((A == B) | (A.isna() & B.isna()))).sum().sum()); print(f"tree inputs: {len(A)} moments x {A.shape[1]}, {n} changed")
    v = Z["view"][0][0]; net = RallyNet([t.shape[1] for t in v], Z["view"][0][1].shape[1]).eval(); worst = 0
    with torch.no_grad():
        for r, i in list(zip(q.R, s))[::50]:
            tok = [torch.from_numpy(t[Z["st"][r]:Z["en"][r]].copy())[None] for t in v]; k = i - Z["st"][r]; u = net(tok)[0, k]
            for t in tok:
                t[0, k + 1:] = torch.randn_like(t[0, k + 1:]) * 3
            worst = max(worst, float((net(tok)[0, k] - u).abs().max()))
    print(f"network: largest change {worst:.1e}"); assert n == 0 and worst < 1e-4, "something after the moment is read"


if __name__ == "__main__":
    main()
