"""Who wins the rally at each hit, from the state of next shot's whole-rally network, whose weights stay as they are.

    python scripts/eval/win_probe.py --prep PREP.pkl --start 'DIR/NAME_s0_f{f}.pt' --out DIR [--folds 0 1 2 3 4]

NAME: scripts/eval/rally_next.py weights, trained without fold f. The network reads every rally up to each step from both
sides (looking back only, not told when the next hit comes). On its 128 numbers per side, at the hits of the other folds,
three small models are trained: logistic on near minus far; 4-way logistic (rally ends on this shot or not x hitter
wins or not); 4-way trees. Saved per run: their mean and each one.
"""
import argparse
import os
import pickle
import sys
import time
import warnings

import lightgbm as lgb
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from rallychain.flight.rally_net import RallyNet  # noqa: E402

warnings.filterwarnings("ignore")


def embed(Z, path, step, batch=4000):
    """Network state at the given steps, near and far view: (len(step), 128) each."""
    st, view = Z["st"], Z["view"]; net = RallyNet([t.shape[1] for t in view[0][0]], view[0][1].shape[1]); net.load_state_dict(torch.load(path)); net.eval(); i = np.maximum(step, 0)
    r_ = np.searchsorted(st, i, "right") - 1; stop = np.zeros(len(st), int); np.maximum.at(stop, r_, i + 1); rs = np.unique(r_); rs = rs[np.argsort((stop - st)[rs])]; out = np.zeros((2, len(step), 2 * net.kind.shape[1]), np.float32); rows = np.argsort(r_, kind="stable"); at = np.searchsorted(r_[rows], rs), np.searchsorted(r_[rows], rs, "right"); k = 0
    with torch.no_grad():
        while k < len(rs):
            n = 1
            while k + n < len(rs) and (n + 1) * (stop - st)[rs[k + n]] < batch:
                n += 1
            b = rs[k:k + n]; T = (stop - st)[b].max()
            for v in (0, 1):
                tok = [torch.zeros(n, T, t.shape[1]) for t in view[v][0]]
                for j, r in enumerate(b):
                    for q, t in zip(tok, view[v][0]):
                        q[j, :stop[r] - st[r]] = torch.from_numpy(t[st[r]:stop[r]])
                h = net(tok).numpy()
                for j, r in enumerate(b):
                    w = rows[at[0][k + j]:at[1][k + j]]; out[v, w] = h[j, i[w] - st[r]]
            k += n
    return out


def small_models(E, d, f, seed):
    far, win, last, tr = d.far.to_numpy(), d.win.to_numpy(), d.is_last.to_numpy(), ((d.fold != f) & (d.step >= 0)).to_numpy(); te = (d.fold == f).to_numpy(); sg = np.where(far, -1.0, 1.0)[:, None]
    A = (E[0] - E[1]) * sg; A = A / (A[tr].std(0) + 1e-6); H = np.where(far[:, None], np.c_[E[1], E[0]], np.c_[E[0], E[1]]); S = StandardScaler().fit(H[tr]); y4 = (2 * last + win)[tr]; P = {}
    P["sides"] = LogisticRegression(C=5 / tr.sum(), fit_intercept=False, max_iter=300).fit(A[tr], win[tr]).predict_proba(A[te])[:, 1]
    q = LogisticRegression(C=1e-4, max_iter=200).fit(S.transform(H[tr]), y4).predict_proba(S.transform(H[te])); P["logistic4"] = q[:, 1] + q[:, 3]
    q = np.mean([lgb.LGBMClassifier(n_estimators=300, learning_rate=0.02, num_leaves=7, min_child_samples=500, subsample=0.8, subsample_freq=1, colsample_bytree=0.2, reg_lambda=5.0, verbose=-1, n_jobs=1, random_state=10 * seed + s).fit(H[tr], y4).predict_proba(H[te]) for s in range(2)], 0); P["trees4"] = q[:, 1] + q[:, 3]
    none = (d.step < 0).to_numpy()[te]; return {k: np.where(none, 0.5, p) for k, p in P.items()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--prep", required=True); ap.add_argument("--start", required=True); ap.add_argument("--out", required=True); ap.add_argument("--tag", default="probe"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4]); ap.add_argument("--merge", action="store_true")
    a = ap.parse_args(); torch.set_num_threads(1); Z = pickle.load(open(a.prep, "rb")); d = Z["d"]; os.makedirs(a.out, exist_ok=True); t0 = time.time(); part = f"{a.out}/{a.tag}_s{a.seed}_fold%d.npz"
    if a.merge:
        P = {}
        for f in a.folds:
            z = np.load(part % f)
            for k in z.files:
                P.setdefault(k, np.full(len(d), np.nan))[(d.fold == f).to_numpy()] = z[k]
        assert all(np.isfinite(p).all() for p in P.values()); np.savez_compressed(f"{a.out}/{a.tag}_s{a.seed}.npz", p=np.mean(list(P.values()), 0), **P); return
    for f in a.folds:
        np.savez_compressed(part % f, **small_models(embed(Z, a.start.format(f=f), d.step.to_numpy()), d, f, a.seed)); print(f"fold {f} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
