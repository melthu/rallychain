"""Re-check the best-shot greedy policy (PR #11: one-step DR gain +2.3 pts [1.4, 3.3]) inside the
G3 simulator, on the 72 tuning matches (split A, each fold's models fit on the other 4 folds).

Policy (as Dec 14 / PR #11): at each of its strokes the policy player plays
argmax_a Q(s, a) over shots with P(a | s) >= 5%, Q = the PR #3 LightGBM P(hitter wins | state, shot)
(value.STATE + ACTION), P = the G1 next-shot model.

  one-step   real mid-rally states (strokes >= 2): play the greedy shot once, then both players follow
             the simulator; vs the simulator's own shot draw ("behaviour"); vs a random allowed shot
             (placebo). Directly comparable with the one-step DR estimate.
  full       from the real serve states, one player follows the greedy policy on every stroke of
             the rally (server, then receiver), the other the simulator.
Gains = P(policy player wins the rally) difference, 95% CI by bootstrapping matches.

    python scripts/sim/best_shot_sim.py --states 600 --n-rep 4
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.chdir(ROOT)
from run_value import P as VP  # noqa: E402
from rallychain.data import N_TYPES, SHOT_TYPES  # noqa: E402
from rallychain.sim.end_model import end_table  # noqa: E402
from rallychain.sim.simulator import FoldModels  # noqa: E402
from rallychain.splits import N_FOLDS, assert_no_canary, assert_no_test  # noqa: E402
from rallychain.tasks import dev_strokes  # noqa: E402
from rallychain.value import ACTION, STATE, design, load_value_table  # noqa: E402

THR = 0.05


def value_rows(active: pd.DataFrame) -> pd.DataFrame:
    """value.STATE features for every row of a (simulated) stroke table, row order kept."""
    a = active.copy()
    a["getpoint_player"], a["player"] = "X", "Y"   # no outcome is used by STATE; satisfies the loader
    return load_value_table(a)


def fit_q(d: pd.DataFrame, test_fold: int, seed=0):
    import lightgbm as lgb
    v = load_value_table(d[d.fold != test_fold])
    X = design(v, STATE + ACTION)
    return lgb.LGBMClassifier(**VP, random_state=seed, n_jobs=2).fit(X, v.win.to_numpy())


def q_all(Qm, active, rows):
    V = value_rows(active)
    X = design(V, STATE + ACTION).iloc[rows].copy()
    out = np.zeros((len(rows), N_TYPES))
    for a in range(N_TYPES):
        X["shot_id"] = pd.Categorical(np.full(len(rows), a), categories=list(range(N_TYPES + 1)))
        out[:, a] = Qm.predict_proba(X)[:, 1]
    return out


def winner_of(S: pd.DataFrame) -> pd.Series:
    """Per simulated rally: name of the rally winner."""
    last = S.groupby("rally_id", sort=False).tail(1).set_index("rally_id")
    return pd.Series(np.where(last.o == 1, last.hitter, last.opponent), index=last.index)


def boot_ci(diff: pd.Series, groups: pd.Series, rng, n=500):
    g = diff.groupby(groups).agg(["sum", "count"])
    mats = g.index.to_numpy()
    bs = []
    for _ in range(n):
        s = g.loc[rng.choice(mats, len(mats))]
        bs.append(s["sum"].sum() / s["count"].sum())
    return float(np.quantile(bs, .025)), float(np.quantile(bs, .975))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", type=int, default=600, help="one-step states per fold")
    ap.add_argument("--n-rep", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(N_FOLDS)))
    ap.add_argument("--skip-full", action="store_true")
    ap.add_argument("--config", default="base", help="simulator config from eval_sim.CONFIGS")
    ap.add_argument("--thr-extra", type=float, nargs="*", default=[0.2, 0.4],
                    help="one-step only: greedy restricted to shots the model gives >= thr (overlap check)")
    a = ap.parse_args()
    d = end_table(dev_strokes("A"))
    assert_no_test(d.match); assert_no_canary(d.match)
    rng = np.random.default_rng(a.seed)
    one, full, mixes = [], [], []
    t0 = time.time()
    for f in a.folds:
        sys.path.insert(0, os.path.join(ROOT, "scripts", "sim"))
        from eval_sim import CONFIGS
        M = FoldModels(d, f, seed=a.seed, threads=a.threads, cache_key="A", **CONFIGS[a.config])
        Qm = fit_q(d, f, a.seed)
        te = d[d.fold == f]
        # ---- one-step ----
        cand = te[(te.ball_round >= 2) & (te.y < N_TYPES)]
        cand = cand[cand.groupby("rally_id").getpoint_player.transform("last").notna()]
        pick = cand.sample(min(a.states, len(cand)), random_state=a.seed + f)
        rows = []
        for i, r in enumerate(pick.itertuples()):
            pre = te[(te.rally_id == r.rally_id) & (te.ball_round <= r.ball_round)].copy()
            pre["start_id"] = f"{r.rally_id}@{r.ball_round}"
            rows.append(pre)
        starts = pd.concat(rows, ignore_index=True)
        sids = starts.start_id.unique()
        cur = starts.groupby("start_id", sort=False).tail(1)
        # P and Q at the real state (the simulator's own features)
        from rallychain.sim.features import sim_features
        st = starts.copy()
        lastmask = st.index.isin(cur.index)
        st.loc[lastmask, "y"] = 18
        for c in ["landing_cx", "landing_cy", "landing_height", "landing_area", "flaw", "backhand", "aroundhead"]:
            st.loc[lastmask, c] = np.nan
        st["rally_id"] = st.start_id; st["mem_rid"] = starts.rally_id
        st = st.sort_values(["rally_id", "ball_round"], kind="stable").reset_index(drop=True)
        crow = np.flatnonzero((st.groupby("rally_id", sort=False).ball_round.transform("max") == st.ball_round).to_numpy())
        F = sim_features(st, crow, M.mem, M.med, M.g1_cols)
        P = M.g1.predict(F, num_iteration=M.g1.best_iteration)
        Q = q_all(Qm, st, crow)
        allowed = P >= THR
        best = np.where(allowed, Q, -np.inf).argmax(1)
        best_hi = {t: np.where(P >= t, Q, -np.inf).argmax(1) for t in a.thr_extra}
        w = allowed / allowed.sum(1, keepdims=True)
        rnd = np.array([rng.choice(N_TYPES, p=w[i]) for i in range(len(w))])
        sid_order = st.rally_id.to_numpy()[crow]
        hitter = pd.Series(st.hitter.to_numpy()[crow], index=sid_order)
        res = {}
        for arm, force in [("behaviour", None), ("greedy", pd.Series(best, index=sid_order)),
                           ("placebo", pd.Series(rnd, index=sid_order))] + \
                [(f"greedy_thr{t}", pd.Series(b, index=sid_order)) for t, b in best_hi.items()]:
            S = M.simulate(starts, np.random.default_rng(10_000 + f), n_rep=a.n_rep, force_first=force)
            wn = winner_of(S)
            base_sid = wn.index.str.rsplit("#s", n=1).str[0]
            res[arm] = pd.Series((wn.to_numpy() == hitter.reindex(base_sid).to_numpy()).astype(float),
                                 index=wn.index).groupby(base_sid).mean()
        o = pd.DataFrame(res)
        o["match"] = te.set_index("rally_id").match.groupby(level=0).first().reindex(
            o.index.str.split("@").str[0]).to_numpy()
        o["fold"], o["best"], o["actual"] = f, pd.Series(best, index=sid_order).reindex(o.index).to_numpy(), \
            cur.set_index("start_id").y.reindex(o.index).to_numpy()
        o["P_best"] = pd.Series(P[np.arange(len(P)), best], index=sid_order).reindex(o.index).to_numpy()
        one.append(o)
        print(f"fold {f} one-step: greedy {100 * (o.greedy - o.behaviour).mean():+.2f} pts, placebo "
              f"{100 * (o.placebo - o.behaviour).mean():+.2f} ({time.time() - t0:.0f}s)", flush=True)
        if a.skip_full:
            continue
        # ---- full rally ----
        serves = te.groupby("rally_id", sort=False).head(1)
        serves = serves[serves.rally_id.isin(te.groupby("rally_id").getpoint_player.last().dropna().index)]
        for who in ("server", "receiver"):
            player = serves.set_index("rally_id").hitter if who == "server" else serves.set_index("rally_id").opponent

            def pol(active, rws, Pp, Fp, player=player):
                base = active.mem_rid.to_numpy()[rws]
                act = active.hitter.to_numpy()[rws] == player.reindex(base).to_numpy()
                if not act.any():
                    return None
                out = np.full(len(rws), -1)
                Qa = q_all(Qm, active, rws[act])
                out[act] = np.where(Pp[act] >= THR, Qa, -np.inf).argmax(1)
                return out
            r2 = {}
            for arm, policy in [("behaviour", None), ("greedy", pol)]:
                S = M.simulate(serves, np.random.default_rng(20_000 + f), n_rep=a.n_rep, policy=policy)
                wn = winner_of(S)
                base = wn.index.str.rsplit("#s", n=1).str[0]
                r2[arm] = pd.Series((wn.to_numpy() == player.reindex(base).to_numpy()).astype(float),
                                    index=wn.index).groupby(base).mean()
                if arm == "greedy":
                    ph = S[S.hitter.to_numpy() == player.reindex(S.mem_rid).to_numpy()]
                    ph = ph[ph.ball_round > 1]
                    mixes.append(ph.y.value_counts().rename(f"{who}_f{f}"))
            o2 = pd.DataFrame(r2)
            o2["who"], o2["fold"] = who, f
            o2["match"] = serves.set_index("rally_id").match.reindex(o2.index).to_numpy()
            full.append(o2)
            print(f"fold {f} full ({who}): greedy {100 * (o2.greedy - o2.behaviour).mean():+.2f} pts "
                  f"({time.time() - t0:.0f}s)", flush=True)
    os.makedirs("results/sim", exist_ok=True)
    tag = "" if a.config == "base" else f"_{a.config}"
    one = pd.concat(one); one.to_csv(f"results/sim/best_shot_one_step{tag}.csv")
    out = {}
    for arm in ["greedy", "placebo"] + [f"greedy_thr{t}" for t in a.thr_extra]:
        diff = one[arm] - one.behaviour
        lo, hi = boot_ci(diff, one.match, rng)
        out[f"one_step_{arm}"] = dict(pts=100 * diff.mean(), lo=100 * lo, hi=100 * hi, n_states=len(one))
    out["one_step_agree_with_pro"] = float((one.best == one.actual).mean())
    if full:
        full = pd.concat(full); full.to_csv(f"results/sim/best_shot_full{tag}.csv")
        for who in ("server", "receiver"):
            x = full[full.who == who]
            diff = x.greedy - x.behaviour
            lo, hi = boot_ci(diff, x.match, rng)
            out[f"full_{who}"] = dict(pts=100 * diff.mean(), lo=100 * lo, hi=100 * hi,
                                      p_win_behaviour=float(x.behaviour.mean()), n_rallies=len(x))
        mx = pd.concat(mixes, axis=1).fillna(0).sum(1)
        mx = (mx / mx.sum()).rename(index=dict(enumerate(SHOT_TYPES)))
        pro = d[(d.ball_round > 1) & (d.y < N_TYPES)].y.value_counts(normalize=True).rename(index=dict(enumerate(SHOT_TYPES)))
        mixdf = pd.DataFrame({"policy_in_sim": mx, "pros": pro}).fillna(0).sort_values("policy_in_sim", ascending=False)
        mixdf.round(4).to_csv(f"results/sim/best_shot_policy_mix{tag}.csv")
        print(mixdf.round(3).head(8).to_string())
    json.dump(out, open(f"results/sim/best_shot_sim{tag}.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
