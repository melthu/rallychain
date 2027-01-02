"""Direct DIRECTION model for G1 calls: LightGBM P(direction | history, contact, shot type).

    python scripts/eval/dir_model.py lgbm_dir --splits A --seeds 0 [--blocks dirmem]

Trained with the TRUE shot type as a categorical input; predicted at every one of the 18 types, so
P(call) = sum_type P(type) P(dir | type) (scripts/eval/calls.py convert ... --dir <name>).
Features: the lgbm_fe5_tuned table (contact + frame, rally, memory, memory2, tempo; 2 lags) plus
from-lane and the hit point of the target (known at contact), and optional blocks:
  dirmem   per hitter: direction mix of their earlier shots in this match (by from-lane kind),
           smoothed; directions of the last 2 shots of the rally.
OOF saved to results/oof/eval/g1dir/<name>/<split>_s<seed>.npz (P_dir (N,18,3)); also logged as a
g1dir run with direction log loss / accuracy at the true type.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
from calls import table  # noqa: E402
from rallychain import calls as C  # noqa: E402
from rallychain.data import N_TYPES  # noqa: E402
from rallychain.eval import ledger  # noqa: E402
from rallychain.eval.models import _inner_es  # noqa: E402
from run import oof_path  # noqa: E402

FE5 = ("frame", "rally", "memory", "memory2", "tempo")


def dirmem_block(d, t, tau=10.0):
    """Causal per-hitter direction memory (earlier rallies of the match) + last two directions."""
    from rallychain.nn.seq import add_frames  # noqa: F401  (d already has frames)
    all_lab = C.labels(d)
    dd = pd.DataFrame({"match": d.match, "rally_id": d.rally_id, "hitter": d.hitter,
                       "fl": all_lab["from_lane"], "dir": np.where(np.isnan(d.landing_u), -1, all_lab["dir"])},
                      index=d.index)
    out = pd.DataFrame(index=t.index)
    # last two directions in this rally (any hitter), with their from-lane kind
    for k in (1, 2):
        out[f"dir_lag{k}"] = dd.groupby("rally_id").dir.shift(k).loc[t.index].fillna(-2)
    # per hitter, per from-lane kind (side/centre): counts of each direction in EARLIER rallies
    dd["kind"] = (dd.fl == 1).astype(int)
    for kind in (0, 1):
        for j in range(3):
            hit = ((dd.kind == kind) & (dd.dir == j)).astype(float)
            # cumulative count up to the previous rally of this hitter in the match
            r_cnt = hit.groupby([dd.match, dd.hitter, dd.rally_id], sort=False).sum()
            cum = r_cnt.groupby(level=[0, 1]).cumsum() - r_cnt
            dd[f"c{kind}{j}"] = cum.reindex(pd.MultiIndex.from_arrays([dd.match, dd.hitter, dd.rally_id])).to_numpy()
        tot = sum(dd[f"c{kind}{j}"] for j in range(3))
        base = np.array([0.56, 0.14, 0.30]) if kind == 0 else np.array([0.4, 0.2, 0.4])
        for j in range(3):
            out[f"dmem{kind}{j}"] = ((dd[f"c{kind}{j}"] + tau * base[j]) / (tot + tau)).loc[t.index]
        out[f"dmem{kind}_n"] = tot.loc[t.index]
    return out


def features(split, blocks):
    from rallychain.lgbm_fe import build_fe
    from rallychain.nn.seq import add_frames
    from rallychain.tasks import dev_strokes
    t = table(split)
    d = dev_strokes(split)
    X = build_fe(d, FE5, "contact", 2).loc[t.index].copy()
    X["from_lane"] = t.c_from_lane.to_numpy()
    X["hit_u_t"] = t.hit_u.to_numpy(); X["hit_v_t"] = t.hit_v.to_numpy()
    if "dirmem" in blocks:
        X = pd.concat([X, dirmem_block(add_frames(d), t)], axis=1)
    return t, X


def mlp_dir(X, t, yd, ok, fold, matches, seed, threads):
    """P(dir | features, type) with an MLP; type one-hot, predicted at all 18 types."""
    import torch
    from rallychain.eval.models import _mlp_train
    torch.set_num_threads(threads)
    Xn = X.drop(columns=["shot_type"])
    cats = [c for c in Xn.columns if str(Xn[c].dtype) == "category"]
    num = Xn.drop(columns=cats).to_numpy(float); miss = np.isnan(num); keep = miss.any(0)
    oh = pd.get_dummies(Xn[cats].astype(str)).to_numpy(float)
    yt = np.minimum(t.y.to_numpy(), N_TYPES - 1)
    Pd = np.zeros((len(t), N_TYPES, 3), np.float32)
    for f in range(5):
        tr, te = (fold != f) & ok, fold == f
        es = np.isin(matches, list(_inner_es(matches[fold != f], f))) & tr
        fit = tr & ~es
        mu = np.nanmean(num[fit], 0); sd = np.nanstd(num[fit], 0) + 1e-6
        base = np.concatenate([np.nan_to_num((num - mu) / sd).clip(-6, 6), miss[:, keep], oh], 1)
        def design(types):
            return torch.tensor(np.concatenate([base, np.eye(N_TYPES)[types]], 1), dtype=torch.float32)
        A = design(yt); Y = torch.tensor(np.where(ok, yd, 0))
        # train once; predict each type by swapping the one-hot (te rows only)
        nets = {}
        def keep_net(net):
            nets["n"] = net
        P_true = _mlp_train(A, Y, fit, es, te, seed, 512, 2, 0.3, 5e-4, 1e-3, 3, return_net=keep_net)
        net = nets["n"]
        with torch.no_grad():
            for k in range(N_TYPES):
                Ak = design(np.full(len(t), k))[np.where(te)[0]]
                Pd[te, k] = torch.softmax(net(Ak), -1).numpy()
        print("mlp dir fold", f, flush=True)
    return Pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--blocks", nargs="*", default=[])
    ap.add_argument("--splits", nargs="+", default=["A"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--prm", default="{}", help="JSON overrides of the LightGBM params")
    ap.add_argument("--mlp", action="store_true", help="MLP (2x512) instead of LightGBM, shot type one-hot")
    a = ap.parse_args()
    import lightgbm as lgb
    from rallychain.lgbm_features import PARAMS, REG
    for split in a.splits:
        t, X = features(split, a.blocks)
        X["shot_type"] = pd.Categorical(np.minimum(t.y.to_numpy(), N_TYPES - 1), categories=range(N_TYPES))
        yd, ok = t.c_dir.to_numpy(), t.c_call.to_numpy() >= 0
        fold, matches = t.fold.to_numpy(), t.match.to_numpy()
        for seed in a.seeds:
            prm = {**PARAMS, **REG, "objective": "multiclass", "num_class": 3, "learning_rate": 0.02,
                   "feature_fraction": 0.6, "lambda_l2": 10.0, "seed": seed, "num_threads": a.threads, **json.loads(a.prm)}
            Pd = np.zeros((len(t), N_TYPES, 3), np.float32)
            if a.mlp:
                Pd = mlp_dir(X, t, yd, ok, fold, matches, seed, a.threads)
            for f in ([] if a.mlp else range(5)):
                tr, te = (fold != f) & ok, fold == f
                es = np.isin(matches, list(_inner_es(matches[fold != f], f))) & tr
                fit = tr & ~es
                b = lgb.train(prm, lgb.Dataset(X[fit], yd[fit]), 4000, valid_sets=[lgb.Dataset(X[es], yd[es])],
                              callbacks=[lgb.early_stopping(50, verbose=False)])
                Xte = X[te]
                for k in range(N_TYPES):
                    Xk = Xte.copy(); Xk["shot_type"] = pd.Categorical(np.full(len(Xk), k), categories=range(N_TYPES))
                    Pd[te, k] = b.predict(Xk, num_iteration=b.best_iteration)
                print(split, seed, f, b.best_iteration, flush=True)
            p = oof_path("g1dir", a.name, split, seed)
            np.savez_compressed(p, idx=t.index.to_numpy(), P_dir=Pd)
            r = np.arange(len(t)); yt = np.minimum(t.y.to_numpy(), N_TYPES - 1)
            pt = Pd[r, yt]
            per = {"dir_nll": [], "dir_acc": []}
            for f in range(5):
                m = (fold == f) & ok
                per["dir_nll"].append(float(-np.log(pt[m, yd[m]]).mean()))
                per["dir_acc"].append(float((pt[m].argmax(1) == yd[m]).mean()))
            ov = {"dir_nll": float(-np.log(pt[ok, yd[ok]]).mean()), "dir_acc": float((pt[ok].argmax(1) == yd[ok]).mean())}
            rec = ledger.append("run", goal="g1dir", model=a.name, split=split, seed=seed, overall=ov, per_fold=per,
                                gates=[], complexity=1.5, oof=p, blocks=a.blocks, prm=a.prm,
                                note="scripts/eval/dir_model.py (hgckix): direction at the TRUE type")
            print(rec["id"], a.name, split, seed, ov, flush=True)


if __name__ == "__main__":
    main()
