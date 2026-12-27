"""Is the small win model underfitting? Training v held-out log loss as it trains, for the adopted size, a far bigger one and
the bigger one on random winners.

    python scripts/eval/win_fit_check.py --prep PREP.pkl --start 'DIR/NAME_s0_f{f}.pt' --out DIR --folds 0

All read the frozen next-shot network's state just before each hit (scripts/eval/win_probe.py). trees = its 4-way trees, by
boosting round; big = a 2 x 512 network without dropout or weight decay, by epoch; shuffled = big, with the winners of the
training rallies dealt out at random, so all it can do is memorise; share = trees on a quarter, half and all of the training matches.
Rows: step, then log loss for training and held-out strokes: all, and with 0, 1, 2-3, 4+ strokes still to come.
"""
import argparse
import os
import pickle
import sys

import lightgbm as lgb
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from win_probe import embed  # noqa: E402

ROUNDS = [0, 10, 25, 50, 100, 150, 200, 300, 400, 600, 800, 1200]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--prep", required=True); ap.add_argument("--start", required=True); ap.add_argument("--out", required=True); ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4]); ap.add_argument("--epochs", type=int, default=30); a = ap.parse_args()
    torch.set_num_threads(1); Z = pickle.load(open(a.prep, "rb")); d = Z["d"]; d = d[d.step >= 0].reset_index(drop=True); win, last, far = d.win.to_numpy(), d.is_last.to_numpy(), d.far.to_numpy(); g = np.digitize(d.to_end, [1, 2, 4])

    def loss(p, y, k):
        l = -np.log(np.where(y[k] == 1, p, 1 - p).clip(1e-6)); return [l.mean(), *(l[g[k] == j].mean() for j in range(4))]
    for f in a.folds:
        E = embed(Z, a.start.format(f=f), d.step.to_numpy()); H = np.where(far[:, None], np.c_[E[1], E[0]], np.c_[E[0], E[1]]); tr, te = np.flatnonzero(d.fold != f), np.flatnonzero(d.fold == f); R = {}; ms = np.random.default_rng(f).permutation(np.unique(d.match[tr]))
        P = dict(num_leaves=7, learning_rate=0.02, min_child_samples=500, subsample=0.8, subsample_freq=1, colsample_bytree=0.2, reg_lambda=5.0, verbose=-1, n_jobs=1, random_state=0); y4 = 2 * last + win
        for name, part in (("trees", 1.0), ("share0.25", 0.25), ("share0.5", 0.5)):
            k = tr[np.isin(d.match.to_numpy()[tr], ms[:round(part * len(ms))])]; m = lgb.LGBMClassifier(n_estimators=ROUNDS[-1] if part == 1 else 300, **P).fit(H[k], y4[k]); out = []
            for n in ROUNDS if part == 1 else [300]:
                q = [(lambda v: v[:, 1] + v[:, 3])(m.predict_proba(H[i], num_iteration=n)) if n else np.full(len(i), 0.5) for i in (k, te)]; out.append([n, *loss(q[0], win, k), *loss(q[1], win, te)])
            R[name] = np.array(out)
        mu, sd = H[tr].mean(0), H[tr].std(0) + 1e-6; X = torch.tensor((H - mu) / sd); rid = d.rally_id.astype("category").cat.codes.to_numpy(); rng = np.random.default_rng(f)
        coin = rng.integers(0, 2, rid.max() + 1)[rid]; fake = np.where(far, 1 - coin, coin)
        for name, y in (("big", win), ("shuffled", fake)):
            torch.manual_seed(0); net = torch.nn.Sequential(torch.nn.Linear(256, 512), torch.nn.GELU(), torch.nn.Linear(512, 512), torch.nn.GELU(), torch.nn.Linear(512, 1)); opt = torch.optim.Adam(net.parameters(), lr=3e-4); Y = torch.tensor(y, dtype=torch.float32); out = []
            for ep in range(a.epochs + 1):
                with torch.no_grad():
                    q = [net(X[i])[:, 0].sigmoid().numpy() for i in (tr, te)]
                out.append([ep, *loss(q[0], y, tr), *loss(q[1], win, te)])
                for b in np.array_split(rng.permutation(tr), len(tr) // 256):
                    opt.zero_grad(); torch.nn.functional.binary_cross_entropy_with_logits(net(X[b])[:, 0], Y[b]).backward(); opt.step()
            R[name] = np.array(out)
        np.savez(f"{a.out}/fit_f{f}.npz", **R); print(f, {k: (v[-1, 1].round(4), v[-1, 6].round(4), v[:, 6].min().round(4)) for k, v in R.items()}, flush=True)


if __name__ == "__main__":
    main()
