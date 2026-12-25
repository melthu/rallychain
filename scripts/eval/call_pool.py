"""Main next-shot score from video: log loss of the CALL (shot + direction) of a pool of saved forecasts.

    python scripts/eval/call_pool.py --file XHAT.csv --name calls_video@geo2_67 \
        --types lgbm_fe5_tuned@xhat3dpose_geo2_67 flightnet@geo2_67_d1:0,1,2 --dirs lgbm_dir_video@geo2_67_hit flightnet@geo2_67_d1:0,1,2#head ...

--types: folders under results/oof/eval/g1, P (N,18); ":0,1,2" averages seeds. --dirs: P(direction | type) (N,18,3) from
results/oof/eval/g1dir (P_dir) or from a g1 run: #head (network output), #flight (counted from its sampled flights).
P ~ prod P_i^w_i, separately for shot and direction; the weights of a fold come from the other folds. Saves the calls
under results/oof/eval/g1call and one ledger row (goal g1call), with the 18-type score beside it. --ref: a saved g1call
run (file or name) on the same strokes, compared by match.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from rallychain import calls as C  # noqa: E402
from rallychain.eval import ledger  # noqa: E402
from rallychain.eval.scorers import _g1, score_g1call  # noqa: E402
from rallychain.nn.seq import add_frames  # noqa: E402
from rallychain.splits import N_FOLDS, assert_no_canary, assert_no_test  # noqa: E402
from rallychain.xhat_gap import label_table  # noqa: E402


def load(spec, idx, kind):
    spec, _, key = spec.partition("#"); name, _, seeds = spec.partition(":"); out = 0; seeds = (seeds or "0").split(",")
    for s in seeds:
        p = f"results/oof/eval/g1dir/{name}/A_s{s}.npz"
        z = np.load(p if kind == "dir" and os.path.exists(p) else f"results/oof/eval/g1/{name}/A_s{s}.npz")
        o = pd.Series(np.arange(len(z["idx"])), index=z["idx"]).loc[idx].to_numpy()
        P = z["P" if kind == "type" else "dir_" + key if key else "P_dir"][o].astype(float); out = out + P / P.sum(-1, keepdims=True)
    return np.log(np.clip(out / len(seeds), 1e-9, 1))


def pool(Ls, y, fold, ok, pick):
    """Log-linear pool. pick(L) -> (N, classes) rows the weights are fitted on. Returns pooled log P (full shape), weights."""
    X = np.stack([pick(L) for L in Ls], 0); out = np.zeros_like(Ls[0]); W = []
    for f in range(N_FOLDS):
        tr = (fold != f) & ok; A, t = X[:, tr], y[tr]; r = np.arange(len(t))

        def loss(w):
            Z = np.tensordot(w, A, 1); lz = logsumexp(Z, 1); p = np.exp(Z - lz[:, None])
            return (lz - Z[r, t]).mean(), np.array([(p * a).sum(1).mean() - a[r, t].mean() for a in A])
        w = minimize(loss, np.full(len(Ls), 1 / len(Ls)), jac=True, bounds=[(0, None)] * len(Ls), method="L-BFGS-B").x; W.append(w.round(3).tolist())
        Z = sum(c * L[fold == f] for c, L in zip(w, Ls)); out[fold == f] = Z - logsumexp(Z, -1, keepdims=True)
    return out, W


def by_match(d, match, n=4000):
    ids, g = np.unique(match, return_inverse=True); c, s = np.bincount(g), np.bincount(g, d); r = np.random.default_rng(0).integers(0, len(ids), (n, len(ids)))
    lo, hi = np.percentile(s[r].sum(1) / c[r].sum(1), [2.5, 97.5]); return f"{d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}], better in {(s < 0).sum()} of {len(ids)} matches"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--file", required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--types", nargs="+", required=True); ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--ref", nargs="*", default=[]); ap.add_argument("--no-save", action="store_true"); ap.add_argument("--without")
    a = ap.parse_args(); x = pd.read_csv(a.file); lab = label_table("A", x.match.unique()); assert_no_test(lab.match); assert_no_canary(lab.match)
    L = C.labels(add_frames(lab)); at = lab.is_target.to_numpy(); t = lab[at]; y, fold, match = t.y.to_numpy(), t.fold.to_numpy(), t.match.to_numpy()
    yc, yd = L["call"][at], L["dir"][at]; ok = yc >= 0; i = np.arange(len(y))
    lt, wt = pool([load(m, t.index, "type") for m in a.types], y, fold, np.ones(len(y), bool), lambda A: A)
    ld, wd = pool([load(m, t.index, "dir") for m in a.dirs], yd, fold, ok, lambda A: A[i, y])
    P = C.calls_from_dir(np.exp(lt), np.exp(ld)); use = np.ones(len(y), bool)
    if a.without:
        use = ~np.isin(match, x.match[x[a.without].astype(bool)].unique())
    s = score_g1call(P[use], yc[use], fold[use]); ty = _g1(np.exp(lt)[use], y[use]); o = s["overall"]
    print(a.name, " ".join(f"{k} {v:.4f}" for k, v in o.items() if isinstance(v, float)), "| 18 types", " ".join(f"{k} {v:.4f}" for k, v in ty.items() if isinstance(v, float)))
    print("   folds", np.round(s["per_fold"]["nll"], 4).tolist(), "weights: types", np.mean(wt, 0).round(2).tolist(), "directions", np.mean(wd, 0).round(2).tolist())
    m = ok & use; n1 = -np.log(P[i, np.maximum(yc, 0)])
    for r in a.ref:
        z = np.load(r if r.endswith(".npz") else f"results/oof/eval/g1call/{r}/A_s0.npz"); q = pd.Series(np.arange(len(z["idx"])), index=z["idx"]).loc[t.index].to_numpy()
        n0 = -np.log(z["P"][q][i, np.maximum(yc, 0)] / z["P"][q].sum(1)); print(f"   vs {r} ({n0[m].mean():.4f}):", by_match((n1 - n0)[m], match[m]))
    if not a.no_save and not a.without:
        p = f"results/oof/eval/g1call/{a.name}/A_s0.npz"; os.makedirs(os.path.dirname(p), exist_ok=True)
        np.savez_compressed(p, idx=t.index.to_numpy(), y=yc, fold=fold, P=P.astype(np.float32), P_type=np.exp(lt).astype(np.float32), P_dir=np.exp(ld).astype(np.float32))
        ledger.append("run", goal="g1call", model=a.name, split="A", seed=0, overall=o, per_fold=s["per_fold"], gates=[], oof=p, matches=int(t.match.nunique()),
                      xhat_file=os.path.basename(a.file), types18={k: v for k, v in ty.items() if isinstance(v, float)}, weights=dict(types=wt, dirs=wd), note=f"video call, scripts/eval/call_pool.py types={a.types} dirs={a.dirs}")


if __name__ == "__main__":
    main()
