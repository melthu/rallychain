"""D: blend a network with LightGBM (at contact). The blend weight for fold f is fit only on the
other four folds' out-of-fold predictions, so no prediction is scored by a weight that saw it.

Usage: python scripts/blend.py nn_<config> [nn_<config> ...]
Blend = normalised exp(a * log P_net + (1 - a) * log P_lgbm) (a log-linear pool).
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rallychain.metrics import evaluate  # noqa: E402
from rallychain.tasks import dev_strokes  # noqa: E402

LGBM = "results/oof/lgbm_contact+reg.npz"


def pool(Ps, w):
    L = sum(wi * np.log(np.clip(P, 1e-9, 1)) for wi, P in zip(w, Ps))
    L -= L.max(1, keepdims=True)
    E = np.exp(L)
    return E / E.sum(1, keepdims=True)


def nll(P, y):
    return -np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1)).mean()


def main():
    d = dev_strokes()
    lg = np.load(LGBM)
    order = np.argsort(lg["idx"])
    Pl, yl, idx = lg["P"][order], lg["y"][order], lg["idx"][order]
    fold = d.loc[idx, "fold"].to_numpy(); groups = d.loc[idx, "match"].to_numpy()
    grid = np.linspace(0, 1, 21)
    for name in sys.argv[1:]:
        nn = np.load(f"results/oof/{name}.npz")
        o = np.argsort(nn["idx"])
        assert (nn["idx"][o] == idx).all() and (nn["y"][o] == yl).all()
        Pn = nn["P"][o]
        P = np.zeros_like(Pn); ws = []
        for f in range(5):
            tr, te = fold != f, fold == f
            a = grid[np.argmin([nll(pool([Pn[tr], Pl[tr]], [g, 1 - g]), yl[tr]) for g in grid])]
            ws.append(float(a))
            P[te] = pool([Pn[te], Pl[te]], [a, 1 - a])
        res = evaluate(P, yl, groups=groups)
        res.update(model=f"blend_{name}+lgbm", weights_net=ws,
                   per_fold_top1=[float((P[fold == f].argmax(1) == yl[fold == f]).mean()) for f in range(5)])
        print(json.dumps(res), flush=True)
        np.savez_compressed(f"results/oof/blend_{name}.npz", P=P, y=yl, idx=idx)
        with open("results/nn_metrics.jsonl", "a") as fh:
            fh.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
