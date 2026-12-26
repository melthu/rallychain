"""Side number: log loss of the CALL (shot group + direction) for shot forecasts made from video.

    python scripts/eval/call_video.py --file XHAT.csv --move-dir DIR --tag geo2_67 --models MODEL [A+B ...]
    ... --early 0.3 --cut-file cut0.3.npz        forecast made 0.3 s before the hit

P(call) = sum over types of P(type) x P(direction | type). P(type) = saved forecasts under results/oof/eval/g1 (A+B =
average, weight from the other folds). P(direction | type) = one LightGBM shared by all of them, on the inputs of the
boosted trees with pose (scripts/eval/xhat_gap.py), trained with the true type and predicted at all 18, as in
scripts/eval/dir_model.py. The lane the shot is hit from is read from the video, not given; the call to predict
(rallychain/calls.py) comes from the labels. The direction forecast is saved under results/oof/eval/g1dir.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
from rallychain import calls as C  # noqa: E402
from rallychain.data import N_TYPES  # noqa: E402
from rallychain.eval.models import _inner_es  # noqa: E402
from rallychain.eval.scorers import score_g1call  # noqa: E402
from rallychain.lgbm_features import PARAMS, REG  # noqa: E402
from rallychain.nn.seq import add_frames  # noqa: E402
from rallychain.splits import N_FOLDS, assert_no_canary, assert_no_test  # noqa: E402
from rallychain.xhat_gap import label_table, xhat_features  # noqa: E402
from xhat_gap import AFTER_CUTOFF, build3d, fix_cats, pose_columns  # noqa: E402


def direction_given_type(X, y, yd, ok, fold, matches, threads):
    import lightgbm as lgb
    prm = {**PARAMS, **REG, "objective": "multiclass", "num_class": 3, "learning_rate": 0.03, "feature_fraction": 0.6,
           "lambda_l2": 10.0, "seed": 0, "num_threads": threads}
    typ = lambda k: pd.Categorical(k, categories=range(N_TYPES))  # noqa: E731
    X = X.copy(); X["shot_type"] = typ(np.minimum(y, N_TYPES - 1)); D = np.zeros((len(X), N_TYPES, 3), np.float32)
    for f in range(N_FOLDS):
        tr, te = (fold != f) & ok, fold == f
        es = np.isin(matches, list(_inner_es(matches[fold != f], f))) & tr; fit = tr & ~es
        b = lgb.train(prm, lgb.Dataset(X[fit], yd[fit]), 4000, valid_sets=[lgb.Dataset(X[es], yd[es])],
                      callbacks=[lgb.early_stopping(50, verbose=False)])
        Xt = X[te].copy()
        for k in range(N_TYPES):
            Xt["shot_type"] = typ(np.full(len(Xt), k)); D[te, k] = b.predict(Xt, num_iteration=b.best_iteration)
        print(f"direction fold {f}: {b.best_iteration} trees", flush=True)
    return D


def main():
    ap = argparse.ArgumentParser()
    for k in ("file", "move-dir", "tag"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--models", nargs="+", required=True); ap.add_argument("--early", type=float); ap.add_argument("--cut-file")
    ap.add_argument("--no-move", action="store_true", help="leave out the players' movement and poses"); ap.add_argument("--without"); ap.add_argument("--threads", type=int, default=4); ap.add_argument("--out")
    a = ap.parse_args(); x = pd.read_csv(a.file); lab = label_table("A", x.match.unique()); assert_no_test(lab.match); assert_no_canary(lab.match)
    fr = add_frames(lab); L = C.labels(fr); t = lab[lab.is_target]; at = lab.is_target.to_numpy()
    y, fold, matches = t.y.to_numpy(), t.fold.to_numpy(), t.match.to_numpy(); yc, yd = L["call"][at], L["dir"][at]
    name = f"{a.tag}_early{a.early}" if a.early else f"{a.tag}_hit"; name += "_nomove" * a.no_move; assert not (a.early and a.no_move); p = f"results/oof/eval/g1dir/lgbm_dir_video@{name}/A_s0.npz"
    if os.path.exists(p):
        z = np.load(p); assert (z["idx"] == t.index).all(); D = z["P_dir"]
    else:
        X, _ = xhat_features(lab, x, build3d)
        if a.early:
            X = X.drop(columns=[c for c in X if AFTER_CUTOFF.match(c)])
        if not a.no_move:
            X = pd.concat([X, pose_columns(lab, x, X.index, a.move_dir, a.early or 0.1, early=bool(a.early), air=a.cut_file)], axis=1)
        X = fix_cats(X, sorted(set(lab.hitter) | set(lab.opponent)))
        D = direction_given_type(X, y, yd, yc >= 0, fold, matches, a.threads)
        os.makedirs(os.path.dirname(p), exist_ok=True); np.savez_compressed(p, idx=t.index.to_numpy(), P_dir=D)
    ok = yc >= 0
    if a.without:
        ok &= ~np.isin(matches, x.match[x[a.without].astype(bool)].unique())
    nl = lambda P: -np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1))  # noqa: E731

    def load(m):
        if "+" in m:
            A, B = map(load, m.split("+")); P = np.zeros_like(A)
            for f in range(N_FOLDS):
                tr = fold != f; w = min(np.arange(0, 1.01, 0.05), key=lambda w: nl(w * A + (1 - w) * B)[tr].mean())
                P[~tr] = (w * A + (1 - w) * B)[~tr]
            return P
        z = np.load(f"results/oof/eval/g1/{m}/A_s0.npz"); o = pd.Series(np.arange(len(z["idx"])), index=z["idx"]).loc[t.index].to_numpy()
        assert (z["y"][o] == y).all(); return z["P"][o] / z["P"][o].sum(1, keepdims=True)
    dt = D[np.arange(len(y)), np.minimum(y, N_TYPES - 1)][ok]; dn = -np.log(np.clip(dt[np.arange(ok.sum()), yd[ok]], 1e-12, 1)).mean()
    rows = []
    for m in a.models:
        s = score_g1call(C.calls_from_dir(load(m), D)[ok], yc[ok], fold[ok])["overall"]
        rows.append(dict(model=m, when=f"{a.early or 0} s before", n=int(ok.sum()), **{k: v for k, v in s.items() if isinstance(v, float)},
                         direction_nll_true_type=dn, direction_right=(dt.argmax(1) == yd[ok]).mean()))
    R = pd.DataFrame(rows).round(4); print(R.to_string(index=False))
    if a.out:
        R.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
