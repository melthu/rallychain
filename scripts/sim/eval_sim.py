"""Score a simulator configuration on G3 (72 tuning matches, 5 folds by match, one split x seed per call).

Per fold: fit the fold models on the 4 training folds, (1) teacher-forced sim NLL on the held-out
real rallies (-log P(type) - log P(outcome | type) per stroke, serves included), (2) simulate every
held-out rally from its real serve state (n_rep copies), (3) compare real vs simulated rallies:
length, shot mix, error share, and a real-vs-sim classifier (rally-level LightGBM, CV grouped by
match). Real rallies without a recorded winner (3.8%, mostly 1-stroke annotation stubs) are left
out of the comparison, and simulated shot types are hidden at ShuttleSet's unlabelled rate
(annotate). Logs one G3 run to results/ledger.jsonl.

    python scripts/sim/eval_sim.py --config base --split A --seed 0
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from rallychain.data import N_TYPES, UNKNOWN_ID  # noqa: E402
from rallychain.eval import ledger  # noqa: E402
from rallychain.sim.end_feats import GRP  # noqa: E402
from rallychain.eval.scorers import auc, check_gates, score_g3  # noqa: E402
from rallychain.sim.end_model import end_table  # noqa: E402
from rallychain.sim.features import FE5  # noqa: E402
from rallychain.sim.simulator import FoldModels, rally_summary  # noqa: E402
from rallychain.splits import N_FOLDS, assert_no_canary, assert_no_test  # noqa: E402
from rallychain.tasks import dev_strokes  # noqa: E402

CONFIGS = {
    # name: FoldModels kwargs
    "base": dict(),                                   # G1 incumbent lgbm_fe5 + 1b incumbent end_lgbm fe5, K=10
    "k5": dict(k=5),
    "k20": dict(k=20),
    "k40": dict(k=40),
    "end_geo": dict(end_extra="geo"),
    "rel": dict(rel=True),
    "rel_k20": dict(rel=True, k=20),
    "nanfar": dict(nan_far=True),
    "phase": dict(phase=True),
    "nanfar_phase": dict(nan_far=True, phase=True),
    "nanfar_phase_rel": dict(nan_far=True, phase=True, rel=True),
    "stitch5": dict(stitch=0.5),
    "stitch9": dict(stitch=0.9),
    "player": dict(player=True),
    "stitch9_player": dict(stitch=0.9, player=True),
    "match": dict(match_bank=True),
    "match_stitch9": dict(match_bank=True, stitch=0.9),
    "match_cal": dict(match_bank=True, len_calib="es"),
    "cal": dict(len_calib="es"),
    "match_caltr": dict(match_bank=True, len_calib="train"),
}


def annotate(S: pd.DataFrame, d: pd.DataFrame, rng) -> pd.DataFrame:
    """Observation model: ShuttleSet leaves some shot types unlabelled (26% of serves, ~1% of other
    strokes). Mask simulated types at the real rate per position (serve / other) so real-vs-sim
    comparisons are not decided by annotation gaps the simulator cannot (and should not) produce."""
    S = S.copy()
    srv = (S.ball_round == 1).to_numpy()
    for m, rate in ((srv, (d.y[d.ball_round == 1] == UNKNOWN_ID).mean()),
                    (~srv, (d.y[d.ball_round > 1] == UNKNOWN_ID).mean())):
        hide = m & (rng.random(len(S)) < rate)
        S.loc[hide, "y"] = UNKNOWN_ID
    return S


def stats(d: pd.DataFrame) -> dict:
    rs = rally_summary(d)
    known = rs[rs.end >= 0]
    y = d.y[d.y < N_TYPES]
    mix = y.value_counts(normalize=True).reindex(range(N_TYPES), fill_value=0)
    return {"rally_len_mean": float(rs.length.mean()), "error_rate": float((known.end >= 2).mean()),
            "winner_rate": float((known.end == 1).mean()), "server_won": float(known.server_won.mean()),
            "shot_mix": {int(k): float(v) for k, v in mix.items()}}


def rally_features(d: pd.DataFrame) -> pd.DataFrame:
    g = d.groupby("rally_id", sort=False)
    n = g.size()
    X = pd.DataFrame(index=n.index)
    X["length"] = n
    X["end"] = g.o.last().clip(lower=-1)
    oh = pd.get_dummies(d.y.where(d.y < N_TYPES)).reindex(columns=range(N_TYPES), fill_value=0)
    cnt = oh.groupby(d.rally_id, sort=False).sum()
    for t in range(N_TYPES):
        X[f"frac_{t}"] = cnt[t] / n
    pos = g.cumcount() + 1
    from_end = d.rally_id.map(n) - pos + 1
    for k in (1, 2, 3):
        X[f"first{k}"] = d[pos == k].set_index("rally_id").y.reindex(n.index)
        X[f"last{k}"] = d[from_end == k].set_index("rally_id").y.reindex(n.index)
    dep = (d.landing_cy - 480).abs()
    X["land_depth_mean"], X["land_depth_sd"] = dep.groupby(d.rally_id, sort=False).mean(), dep.groupby(d.rally_id, sort=False).std()
    X["land_side_sd"] = d.landing_cx.groupby(d.rally_id, sort=False).std()
    gap = g.frame_num.diff()
    gap = gap.where((gap > 0) & (gap < 300))  # same validity rule as the model's tempo inputs
    gg = gap.groupby(d.rally_id, sort=False)
    X["gap_mean"], X["gap_med"] = gg.mean(), gg.median()
    X["gap_iqr"] = gg.quantile(.75) - gg.quantile(.25)
    mv = np.hypot(d.player_location_cx - d.hit_cx, d.player_location_cy - d.hit_cy)
    X["stretch_mean"] = mv.groupby(d.rally_id, sort=False).mean()
    X["stretch_sd"] = mv.groupby(d.rally_id, sort=False).std()
    X["backhand"] = d.backhand.fillna(0).groupby(d.rally_id, sort=False).mean()
    X["aroundhead"] = d.aroundhead.fillna(0).groupby(d.rally_id, sort=False).mean()
    X["hit_high"] = (d.hit_height == 1).groupby(d.rally_id, sort=False).mean()
    # shot-group transitions (6 groups + other/unknown), as fractions of the rally's transitions
    grp = pd.Series(GRP[np.minimum(d.y.to_numpy(), N_TYPES)], index=d.index)
    tr = grp.groupby(d.rally_id, sort=False).shift(1) * 7 + grp
    T = pd.get_dummies(tr).reindex(columns=[float(i) for i in range(49)], fill_value=0)
    T = T.groupby(d.rally_id, sort=False).sum().div((n - 1).clip(lower=1), axis=0)
    for i in range(49):
        X[f"tr_{i // 7}_{i % 7}"] = T[float(i)]
    X["match"] = g.match.first()
    return X


def disc_auc(real: pd.DataFrame, sim: pd.DataFrame, seed: int) -> tuple[float, pd.Series]:
    """AUC of a rally-level classifier separating real from simulated rallies (5-fold by match).
    Frozen Dec 20 before any simulator change was screened (judge v1): length, ending, shot mix,
    first / last 3 shots, shot-group transitions, landing spread, tempo (valid gaps only),
    footwork stretch, backhand / around-head / high-contact rates."""
    import lightgbm as lgb
    A, B = rally_features(real), rally_features(sim)
    A["is_sim"], B["is_sim"] = 0, 1
    X = pd.concat([A, B])
    for c in [c for c in X if c.startswith(("first", "last"))] + ["end"]:
        X[c] = pd.Categorical(X[c], categories=list(range(-1, N_TYPES + 1)))
    mats = X.match.unique()
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(mats, rng.permutation(len(mats)) % 5))
    f = X.match.map(fold_of).to_numpy()
    y = X.is_sim.to_numpy()
    F = X.drop(columns=["is_sim", "match"])
    p = np.zeros(len(X))
    imp = 0
    for k in range(5):
        tr, te = f != k, f == k
        M = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=40,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1,
                               random_state=seed, n_jobs=2).fit(F[tr], y[tr])
        p[te] = M.predict_proba(F[te])[:, 1]
        imp = imp + pd.Series(M.booster_.feature_importance("gain"), index=F.columns)
    return auc(p, y), (imp / imp.sum()).sort_values(ascending=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="base")
    ap.add_argument("--split", default="A")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--n-rep", type=int, default=2)
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(N_FOLDS)))
    ap.add_argument("--note", default="")
    ap.add_argument("--reuse", action="store_true", help="re-score saved simulations + logp")
    a = ap.parse_args()
    cfg = CONFIGS[a.config]
    d = end_table(dev_strokes(a.split))
    assert_no_test(d.match); assert_no_canary(d.match)
    t0 = time.time()
    lp, fold_ids, sims = [], [], []
    name = f"sim_{a.config}"
    os.makedirs("results/sim", exist_ok=True)
    cache = f"results/sim/{name}_{a.split}_s{a.seed}.pkl"
    for f in ([] if a.reuse else a.folds):
        M = FoldModels(d, f, seed=a.seed, threads=a.threads, cache_key=a.split, **cfg)
        r = M.real_logp(f)
        lp.append(r["logp_type"] + r["logp_end"]); fold_ids.append(np.full(len(r["idx"]), f))
        st = d[d.fold == f].groupby("rally_id", sort=False).head(1)   # the real serve (first row)
        S = M.simulate(st, np.random.default_rng(1000 * a.seed + f), n_rep=a.n_rep)
        S["fold"] = f
        sims.append(S)
        print(f"fold {f}: type nll {-r['logp_type'].mean():.4f} end nll {-r['logp_end'].mean():.4f} "
              f"sim rallies {S.rally_id.nunique()} ({time.time() - t0:.0f}s)", flush=True)
    if a.reuse:
        S, lp, fold_ids = pd.read_pickle(cache)
    else:
        S = pd.concat(sims, ignore_index=True)
        pd.to_pickle((S, lp, fold_ids), cache)
    real = d[d.fold.isin(a.folds)]
    real = real[real.groupby("rally_id").o.transform("last") >= 0]   # rallies with a recorded winner
    S = annotate(S, d, np.random.default_rng(a.seed))
    rst, sst = stats(real), stats(S)
    one = S[S.rally_id.str.endswith("#s0")]
    dauc, imp = disc_auc(real, one, a.seed)
    out = score_g3(np.concatenate(lp), np.concatenate(fold_ids), rst, sst, dauc)
    o = out["overall"]
    o.update(real_len=rst["rally_len_mean"], sim_len=sst["rally_len_mean"], real_err=rst["error_rate"],
             sim_err=sst["error_rate"], real_server_won=rst["server_won"], sim_server_won=sst["server_won"],
             mix_gap_max=float(max(abs(rst["shot_mix"][k] - sst["shot_mix"][k]) for k in rst["shot_mix"]) * 100))
    imp.head(15).to_csv(f"results/sim/{name}_{a.split}_s{a.seed}_disc_importance.csv")
    if len(a.folds) == N_FOLDS:
        rec = ledger.append("run", goal="g3", model=name, split=a.split, seed=a.seed, overall=o,
                            per_fold=out["per_fold"], gates=check_gates("g3", o), complexity=1.0,
                            config=cfg, secs=round(time.time() - t0), note=a.note)
        print("->", rec["id"])
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items()})
    print("real mix vs sim mix (pts):", {k: round((sst["shot_mix"][k] - rst["shot_mix"][k]) * 100, 1)
                                          for k in rst["shot_mix"] if abs(sst["shot_mix"][k] - rst["shot_mix"][k]) > 0.005})
    print("discriminator top features:", imp.head(8).round(3).to_dict())


def _has_parquet():
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    main()
