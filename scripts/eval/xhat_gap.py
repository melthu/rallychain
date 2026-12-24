"""Video gap for next shot: the same LightGBM (lgbm_fe5_tuned settings) trained and scored on three
input records over the same x̂ matches, folds and label targets (rallychain/xhat_gap.py).

    python scripts/eval/xhat_gap.py --xhat v0_52 --splits A B --seeds 0 1 2
    python scripts/eval/xhat_gap.py --xhat cfx_69 --file A=/path/xhat_A0.csv --arms labels labels_vf xhat xhat3d \
        --subset results/xhat/xhat_v0_52_A0.csv --splits A --seeds 0

x̂ file per split: results/xhat/xhat_<xhat>_<split>0.csv unless --file gives one (out-of-fold for that split's folds).
--subset: also score on the matches of this x̂ file only (fair comparison with an earlier, smaller run).
--label-shift: CSV match,delta; adds delta to label frame_num of those matches before matching (use only if the
x̂ frame column is the corrected label clock rather than the raw label clock).
Arm xhat3d = xhat + 3D flight features (f3_*) of the two strokes before the target (rallychain/xhat_gap.f3_lags).
Arm xhat3dpose = xhat3d + both players' feet and pose in the half second before the hit (--move-dir, --move-cut).
Arm early<c>[pose] = forecast c seconds before the hit: nothing read after the cutoff (AFTER_CUTOFF columns dropped, feet at
the cutoff instead of at the hit), with or without pose.
Each (arm, split, seed) is logged to results/ledger.jsonl as goal g1, model lgbm_fe5_tuned@<arm>_<xhat>.
Landing: two L1 LightGBM regressors (court x, y) on the same features; error in metres to the label point.
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import lightgbm as lgb  # noqa: E402

from rallychain.data import N_TYPES  # noqa: E402
from rallychain.eval import ledger  # noqa: E402
from rallychain.eval.models import _inner_es  # noqa: E402
from rallychain.eval.scorers import check_gates, score_g1  # noqa: E402
from rallychain.lgbm_fe import build_fe  # noqa: E402
from rallychain.lgbm_features import PARAMS, REG  # noqa: E402
from rallychain.splits import N_FOLDS, assert_no_canary, assert_no_test  # noqa: E402
from rallychain.xhat_gap import blank_video_missing, f3_lags, label_table, land_err_m, xhat_features  # noqa: E402

BLOCKS, N_LAGS = ("frame", "rally", "memory", "memory2", "tempo"), 2  # = lgbm_fe5_tuned
CLF = {**PARAMS, **REG, "learning_rate": 0.015, "feature_fraction": 0.6, "lambda_l2": 10.0}
REGR = {**{k: v for k, v in CLF.items() if k not in ("objective", "num_class")}, "objective": "l1",
        "learning_rate": 0.03}


def build(t):
    return build_fe(t, BLOCKS, "contact", N_LAGS)


def build3d(t):
    return pd.concat([build(t), f3_lags(t, N_LAGS)], axis=1)


# columns that need the video after the opponent's hit: the flight in the air, its type, where and when it is met
AFTER_CUTOFF = re.compile(r"f3_.*_lag1$|y_lag1$|landing_.*_lag1$|land1_|hitter_to_land1$|r_opp_|mem_reply_|mem2_rep_|tempo1$|"
                          r".*_now$|hitter_to_net$|opp_to_net$|opp_off_centre$|hit_height_now$")


def pose_columns(lab, x, index, folder, cut, early=False, air=None):
    """Feet and pose in the last half second before the matched hit (rallychain/flight/movement.py)."""
    from rallychain.flight.movement import cutoffs, movement
    from rallychain.flight.seq import build as build_seq
    D = build_seq(lab, x); *M, now = movement(D["x"], folder, cutoffs(D["x"], cut) if early else cut, True)
    if early and air:
        z = np.load(air.format(cut=cut)); assert float(z["cut"]) == cut and (z["frame"] == D["x"].frame.to_numpy()).all()
        now = np.concatenate([now, z["feats"]], 1)
    k = now.shape[1] * early; M = np.concatenate(M + [now] * early, 1); hit = D["q"].hit.to_numpy()
    M = np.where((hit >= 0)[:, None], M[np.maximum(hit, 0)], np.nan)
    return pd.DataFrame(M, index=D["q"].lab_idx.to_numpy(), 
                        columns=[f"mv{i}" for i in range(M.shape[1] - k)] + [f"now{i}" for i in range(k)]).reindex(index)


def fix_cats(X, names):
    X = X.copy()
    for c in ("hitter", "opponent"):
        X[c] = pd.Categorical(X[c].astype(object), categories=names)
    for c in [f"y_lag{k}" for k in range(1, N_LAGS + 1)]:
        X[c] = pd.Categorical(pd.to_numeric(X[c].astype(object)), categories=range(N_TYPES + 1))
    for c in X.columns:
        if c not in ("hitter", "opponent") and not c.startswith("y_lag"):
            X[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
    return X


def fit_fold(X, y, land, fold, matches, f, seed, threads, landing=True):
    tr, te = fold != f, fold == f
    es = np.isin(matches, list(_inner_es(matches[tr], f))) & tr
    fit = tr & ~es
    b = lgb.train({**CLF, "seed": seed, "num_threads": threads}, lgb.Dataset(X[fit], y[fit]), 4000,
                  valid_sets=[lgb.Dataset(X[es], y[es])], callbacks=[lgb.early_stopping(50, verbose=False)])
    P = b.predict(X[te], num_iteration=b.best_iteration)
    if not landing:
        return P, np.full(len(P), np.nan)
    pl = []
    for a in range(2):
        ok = np.isfinite(land[:, a])
        r = lgb.train({**REGR, "seed": seed, "num_threads": threads}, lgb.Dataset(X[fit & ok], land[fit & ok, a]),
                      4000, valid_sets=[lgb.Dataset(X[es & ok], land[es & ok, a])],
                      callbacks=[lgb.early_stopping(50, verbose=False)])
        pl.append(r.predict(X[te], num_iteration=r.best_iteration))
    err = land_err_m(pl[0], pl[1], land[te, 0], land[te, 1])
    return P, err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xhat", default="v0_52")
    ap.add_argument("--splits", nargs="+", default=["A", "B"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--arms", nargs="+", default=["labels", "labels_vf", "xhat"])
    ap.add_argument("--threads", type=int, default=4); ap.add_argument("--no-landing", action="store_true")
    ap.add_argument("--file", nargs="*", default=[], help="SPLIT=path of the x̂ CSV")
    ap.add_argument("--subset", default=None, help="x̂ CSV whose matches form a second scored subset")
    ap.add_argument("--move-dir"); ap.add_argument("--move-cut", type=float, default=0.1, help="arm xhat3dpose: see flight/movement.py")
    ap.add_argument("--cut-file", help="early arms: cut_refit.py output, {cut} in the path is replaced by the cutoff")
    ap.add_argument("--label-shift", default=None)
    a = ap.parse_args()
    files = dict(f.split("=", 1) for f in a.file)
    sub = set(pd.read_csv(a.subset, usecols=["match"]).match) if a.subset else None
    shift = (pd.read_csv(a.label_shift).set_index("match").delta.to_dict() if a.label_shift else None)
    summary = []
    for split in a.splits:
        x = pd.read_csv(files.get(split, f"results/xhat/xhat_{a.xhat}_{split}0.csv"))
        lab = label_table(split, x.match.unique(), shift)
        dropped = sorted(set(x.match) - set(lab.match))
        if dropped:
            print(f"{split}: {len(dropped)} x̂ matches are not tuning matches, dropped: {dropped}", flush=True)
            x = x[x.match.isin(set(lab.match))]
        assert_no_test(lab.match); assert_no_canary(lab.match)
        tgt = lab[lab.is_target]
        names = sorted(set(lab.hitter) | set(lab.opponent))
        y, fold, matches = tgt.y.to_numpy(), tgt.fold.to_numpy(), tgt.match.to_numpy()
        land = tgt[["landing_cx", "landing_cy"]].to_numpy(float)
        for arm in a.arms:
            t0 = time.time()
            stats = {}
            if arm == "labels":
                X = build(lab).loc[tgt.index]
            elif arm == "labels_vf":
                X = build(blank_video_missing(lab)).loc[tgt.index]
            elif arm == "xhat":
                X, stats = xhat_features(lab, x, build)
            elif arm == "xhat3d":
                assert any(c.startswith("f3_") for c in x.columns), "x̂ file has no f3_* columns"
                X, stats = xhat_features(lab, x, build3d)
            elif arm == "xhat3dpose":
                X, stats = xhat_features(lab, x, build3d)
                X = pd.concat([X, pose_columns(lab, x, X.index, a.move_dir, a.move_cut)], axis=1)
            elif arm.startswith("early"):      # early0.3 / early0.3pose
                cut = float(arm[5:].replace("pose", "")); X, stats = xhat_features(lab, x, build3d)
                M = pose_columns(lab, x, X.index, a.move_dir, cut, early=True, air=a.cut_file); now = [c for c in M if c.startswith("now")]
                X = pd.concat([X.drop(columns=[c for c in X if AFTER_CUTOFF.match(c)]), M if arm.endswith("pose") else M[now]], axis=1)
            else:
                raise ValueError(arm)
            X = fix_cats(X, names)
            print(f"{split} {arm}: features {X.shape} ({time.time() - t0:.0f}s) {stats}", flush=True)
            for seed in a.seeds:
                Ps, errs, fs = [], [], []
                for f in range(N_FOLDS):
                    P, e = fit_fold(X, y, land, fold, matches, f, seed, a.threads, not a.no_landing)
                    Ps.append(P); errs.append(e); fs.append(np.full(len(e), f))
                order = np.concatenate([np.flatnonzero(fold == f) for f in range(N_FOLDS)])
                P, err, fo = np.concatenate(Ps), np.concatenate(errs), np.concatenate(fs)
                s = score_g1(P, y[order], fo, err)
                model = f"lgbm_fe5_tuned@{arm}_{a.xhat}"
                oof = f"results/oof/eval/g1/{model}/{split}_s{seed}.npz"
                os.makedirs(os.path.dirname(oof), exist_ok=True)
                np.savez_compressed(oof, P=P, y=y[order], fold=fo, land_err_m=err, idx=tgt.index.to_numpy()[order])
                rec = ledger.append("run", goal="g1", model=model, split=split, seed=seed, overall=s["overall"],
                                    per_fold=s["per_fold"], gates=check_gates("g1", s["overall"]), complexity=1.45,
                                    oof=oof, secs=round(time.time() - t0), matches=int(lab.match.nunique()), xhat_file=files.get(split, ""),
                                    note=f"video gap: input={arm}, x̂={a.xhat} (out-of-fold), targets = label type+landing "
                                         f"of every label stroke >=2 in these matches; landing = L1 LightGBM point. {json.dumps(stats)}")
                o = s["overall"]
                if sub:
                    ms = np.isin(matches[order], list(sub))
                    ss = score_g1(P[ms], y[order][ms], fo[ms], err[ms])["overall"]
                    ledger.append("note", goal="g1", model=model, split=split, seed=seed, parent=rec["id"],
                                  subset=os.path.basename(a.subset), n_matches=int(len(set(matches[order][ms]))), overall=ss)
                    summary.append(dict(split=split, arm=arm + "@subset", seed=seed,
                                        **{k: v for k, v in ss.items() if isinstance(v, float)}))
                print(f"-> {rec['id']} {split} {arm} s{seed} " + " ".join(f"{k} {v:.4f}" for k, v in o.items()
                                                                          if isinstance(v, float)), flush=True)
                summary.append(dict(split=split, arm=arm, seed=seed, **{k: v for k, v in o.items() if isinstance(v, float)}))
    S = pd.DataFrame(summary)
    os.makedirs("results/xhat_gap", exist_ok=True)
    S.to_csv(f"results/xhat_gap/{a.xhat}_{''.join(a.splits)}_s{''.join(map(str, a.seeds))}_{'-'.join(a.arms)}.csv", index=False)
    print(S.groupby(["split", "arm"]).mean(numeric_only=True).round(4).to_string())


if __name__ == "__main__":
    main()
