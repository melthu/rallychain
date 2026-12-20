"""G3 rally simulator: whole rallies from the next-shot model (both players), the rally-end model
and an analog sampler for everything continuous.

One simulated stroke t (hitter h, contact fields of t known):
  1. shot type   ~ P(type | history, contact)         G1 model (serves: P(type | server))
  2. outcome     ~ P(continue/winner/out/net | type, history, contact)   row 1b model
  3. execution   analog: a real training stroke with the same type and outcome whose contact state
                 (contact point, both players' positions, in the hitter's frame) is among the K
                 nearest; copy its landing point, landing height/area, flags and, if the rally
                 goes on, the NEXT contact (receiver's and hitter's positions, hit height, flight
                 time / match median). Copying a real transition keeps landing, footwork and
                 tempo jointly consistent.
  4. continue -> new row t+1 with the opponent as hitter; else the rally ends (winner: h wins;
                 out / net: h loses).
Rallies start from a real rally's serve (its contact fields, score, players) and use the real
earlier rallies of the match as match memory. A policy can replace step 1 for one player.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data import N_TYPES, UNKNOWN_ID
from ..lgbm_fe import _hitter_flip, _rot, build_fe
from .end_model import end_table, shot_now
from .features import FE5, MatchMemory, match_tempo_median, sim_features

STATE = ["cu", "cv", "pu", "pv", "ou", "ov"]
STATE_W = np.array([1.0, 1.0, 0.7, 0.7, 0.7, 0.7])
ROW_COPY = ["landing_height", "landing_area", "hit_area", "backhand", "aroundhead", "flaw"]
SIM_COLS = ["match", "rally_id", "mem_rid", "set", "rally", "ball_round", "frame_num", "hitter",
            "opponent", "score_hitter", "score_opponent", "y", "aroundhead", "backhand", "hit_height",
            "hit_area", "hit_cx", "hit_cy", "landing_height", "landing_area", "landing_cx", "landing_cy",
            "player_location_area", "player_location_cx", "player_location_cy",
            "opponent_location_area", "opponent_location_cx", "opponent_location_cy", "flaw", "o"]


def hitter_frame_state(d: pd.DataFrame, flip: np.ndarray) -> np.ndarray:
    g = d.groupby("rally_id", sort=False)
    cx = g.landing_cx.shift(1).fillna(d.hit_cx).to_numpy()
    cy = g.landing_cy.shift(1).fillna(d.hit_cy).to_numpy()
    cu, cv = _rot(cx, cy, flip)
    pu, pv = _rot(d.player_location_cx.to_numpy(), d.player_location_cy.to_numpy(), flip)
    ou, ov = _rot(d.opponent_location_cx.to_numpy(), d.opponent_location_cy.to_numpy(), flip)
    return np.stack([cu, cv, pu, pv, ou, ov], 1)


class AnalogBank:
    """Real transitions of the training matches, indexed by (type, outcome)."""

    def __init__(self, d: pd.DataFrame, med: pd.Series, k: int = 10, w=STATE_W):
        from sklearn.neighbors import NearestNeighbors
        d = d.reset_index(drop=True)
        self.k, self.w = k, w
        flip = _hitter_flip(d)
        S = hitter_frame_state(d, flip)
        self.mu = np.nanmean(S, 0); self.sd = np.nanstd(S, 0)
        Z = np.where(np.isnan(S), 0.0, (S - self.mu) / self.sd) * w
        lu, lv = _rot(d.landing_cx.to_numpy(), d.landing_cy.to_numpy(), flip)
        nxt = d.groupby("rally_id", sort=False)
        n_pu, n_pv = _rot(nxt.player_location_cx.shift(-1).to_numpy(), nxt.player_location_cy.shift(-1).to_numpy(), flip)
        n_ou, n_ov = _rot(nxt.opponent_location_cx.shift(-1).to_numpy(), nxt.opponent_location_cy.shift(-1).to_numpy(), flip)
        gap = (nxt.frame_num.shift(-1) - d.frame_num) / d.match.map(med)
        P = pd.DataFrame({"lu": lu, "lv": lv, "n_pu": n_pu, "n_pv": n_pv, "n_ou": n_ou, "n_ov": n_ov,
                          "n_hit_height": nxt.hit_height.shift(-1),
                          "n_pl_area": nxt.player_location_area.shift(-1),
                          "n_op_area": nxt.opponent_location_area.shift(-1), "n_gap": gap})
        for c in ROW_COPY:
            P[c] = d[c].to_numpy()
        ok = (d.o >= 0).to_numpy() & (d.y < N_TYPES).to_numpy()
        self.payload = P.reset_index(drop=True)
        self.Z = Z
        self.groups, self.nn = {}, {}
        y, o = d.y.to_numpy(), d.o.to_numpy()
        from ..lgbm_fe import GROUPS
        grp = np.full(N_TYPES + 1, 6)
        for gi, ids in enumerate(GROUPS.values()):
            grp[ids] = gi
        self.grp = grp
        for key, idx in pd.Series(np.flatnonzero(ok)).groupby(
                [y[ok], o[ok]]).apply(lambda s: s.to_numpy()).items():
            self.groups[("t",) + tuple(int(v) for v in key)] = idx
        for key, idx in pd.Series(np.flatnonzero(ok)).groupby(
                [grp[y[ok]], o[ok]]).apply(lambda s: s.to_numpy()).items():
            self.groups[("g",) + tuple(int(v) for v in key)] = idx
        for key, idx in pd.Series(np.flatnonzero(ok)).groupby(o[ok]).apply(lambda s: s.to_numpy()).items():
            self.groups[("o", int(key))] = idx
        for key, idx in self.groups.items():
            if len(idx) >= 1:
                self.nn[key] = NearestNeighbors(n_neighbors=min(k, len(idx))).fit(Z[idx])

    def sample(self, S: np.ndarray, y: np.ndarray, o: np.ndarray, rng) -> pd.DataFrame:
        Z = np.where(np.isnan(S), 0.0, (S - self.mu) / self.sd) * self.w
        pick = np.zeros(len(S), int)
        for yy, oo in set(zip(y.tolist(), o.tolist())):
            m = np.flatnonzero((y == yy) & (o == oo))
            for key in (("t", yy, oo), ("g", int(self.grp[yy]), oo), ("o", oo)):
                if key in self.groups and len(self.groups[key]) >= min(self.k, 5):
                    break
            idx = self.groups[key]
            _, nb = self.nn[key].kneighbors(Z[m])
            choice = nb[np.arange(len(m)), rng.integers(0, nb.shape[1], len(m))]
            pick[m] = idx[choice]
        return self.payload.iloc[pick].reset_index(drop=True)


def _inner_es(matches, seed):
    tm = np.unique(matches)
    rng = np.random.default_rng(seed)
    return set(rng.choice(tm, max(1, len(tm) // 10), replace=False))


class FoldModels:
    """Everything the simulator needs, fit on the training matches of one fold."""

    def __init__(self, d: pd.DataFrame, test_fold: int, seed: int = 0, threads: int = 4,
                 end_blocks=FE5, end_extra=None, end_params=None, g1_blocks=FE5, k=10):
        import lightgbm as lgb
        from ..eval.models import END_PARAMS
        from ..lgbm_features import PARAMS, REG
        self.d = d if "o" in d else end_table(d)
        d = self.d
        self.med = match_tempo_median(d)
        self.mem = MatchMemory(d)
        tr = (d.fold != test_fold).to_numpy()
        es_m = _inner_es(d.match[tr], test_fold if test_fold >= 0 else 1000)
        es = d.match.isin(es_m).to_numpy() & tr
        fit = tr & ~es
        X = build_fe(d, g1_blocks, "contact", 3)
        self.g1_cols = list(X.columns)
        t = d.is_target.to_numpy()
        prm = dict(PARAMS, **REG, seed=seed, num_threads=threads)
        self.g1 = lgb.train(prm, lgb.Dataset(X[fit & t], d.y[fit & t]), 4000,
                            valid_sets=[lgb.Dataset(X[es & t], d.y[es & t])],
                            callbacks=[lgb.early_stopping(50, verbose=False)])
        XE = X.copy(); XE["shot_now"] = shot_now(d.y)
        self.end_extra = end_extra
        if end_extra:
            from . import end_feats
            self.mean_land = end_feats.type_mean_landing(d[tr])
            XE = pd.concat([XE, end_feats.build(d, end_extra, self.mean_land)], axis=1)
        self.end_cols = list(XE.columns)
        e = d.is_end_target.to_numpy()
        prm = dict(END_PARAMS, **(end_params or {}), seed=seed, num_threads=threads)
        self.end = lgb.train(prm, lgb.Dataset(XE[fit & e], d.o[fit & e]), 4000,
                             valid_sets=[lgb.Dataset(XE[es & e], d.o[es & e])],
                             callbacks=[lgb.early_stopping(50, verbose=False)])
        # serve type | server, shrunk to the tour mix
        s = d[tr & (d.ball_round == 1).to_numpy() & (d.y < N_TYPES).to_numpy()]
        self.serve_glob = np.bincount(s.y, minlength=N_TYPES) + 0.5
        self.serve_glob = self.serve_glob / self.serve_glob.sum()
        self.serve_cnt = {h: np.bincount(g.y, minlength=N_TYPES) for h, g in s.groupby("hitter")}
        self.bank = AnalogBank(d[tr], self.med, k=k)
        self.X_real, self.XE_real = X, XE

    def serve_P(self, hitters) -> np.ndarray:
        a = 20.0
        return np.stack([(self.serve_cnt.get(h, 0) + a * self.serve_glob) /
                         (np.sum(self.serve_cnt.get(h, 0)) + a) for h in hitters])

    # ---------- teacher-forced likelihood on real rallies ----------
    def real_logp(self, test_fold: int) -> dict:
        d = self.d
        te = (d.fold == test_fold).to_numpy()
        rows = te & d.is_end_target.to_numpy()
        idx = np.flatnonzero(rows)
        y, o = d.y.to_numpy()[idx], d.o.to_numpy()[idx]
        PT = np.zeros((len(idx), N_TYPES))
        srv = d.ball_round.to_numpy()[idx] == 1
        PT[~srv] = self.g1.predict(self.X_real.iloc[idx[~srv]], num_iteration=self.g1.best_iteration)
        PT[srv] = self.serve_P(d.hitter.to_numpy()[idx[srv]])
        PO = self.end.predict(self.XE_real.iloc[idx], num_iteration=self.end.best_iteration)
        lt = np.log(np.clip(PT[np.arange(len(idx)), y], 1e-12, 1))
        lo = np.log(np.clip(PO[np.arange(len(idx)), o], 1e-12, 1))
        return {"idx": idx, "logp_type": lt, "logp_end": lo, "serve": srv}

    # ---------- simulation ----------
    def simulate(self, starts: pd.DataFrame, rng, n_rep: int = 1, policy=None, max_len: int = 90,
                 force_first=None) -> pd.DataFrame:
        """starts: real strokes; per start (column start_id, default rally_id) the LAST row is the
        stroke to simulate from (its contact fields are kept, its shot and outcome are drawn), earlier
        rows are the real rally so far. Returns all strokes of the simulated rallies with o.
        policy(sim, rows, P, F) -> types or None, called for every non-serve step (it decides
        for which rows it acts by returning -1 elsewhere). force_first: optional array of types,
        a Series indexed by start_id (or an array in sorted start_id order), played at the first simulated stroke."""
        base = starts.reset_index(drop=True)
        sid = base.start_id if "start_id" in base else base.rally_id
        base = base.assign(_sid=sid.to_numpy()).sort_values(["_sid", "ball_round"], kind="stable").reset_index(drop=True)
        last = (base.groupby("_sid", sort=False).ball_round.transform("max") == base.ball_round).to_numpy()
        reps = []
        for k in range(n_rep):
            b = base.copy()
            b["mem_rid"] = b.rally_id
            b["rally_id"] = b._sid + f"#s{k}"
            reps.append(b)
        cur = pd.concat(reps, ignore_index=True)
        lastr = np.tile(last, n_rep)
        cur.loc[lastr, "y"] = UNKNOWN_ID
        cur["o"] = np.where(lastr, -1, 0)
        for c in ["landing_cx", "landing_cy"] + ROW_COPY:
            cur.loc[lastr, c] = np.nan
        cur["sim_step"] = np.where(lastr, 0, -1)
        force = None
        if force_first is not None:
            ff = force_first if isinstance(force_first, pd.Series) else \
                pd.Series(np.asarray(force_first), index=base._sid[last].to_numpy())
            force = cur.rally_id.str.rsplit("#s", n=1).str[0].map(ff).to_numpy()
        cur = cur[SIM_COLS + ["sim_step"]].copy()
        active = cur
        done = []
        step = 0
        while len(active):
            is_cur = (active.sim_step == step).to_numpy()
            rows = np.flatnonzero(is_cur)
            F = sim_features(active, rows, self.mem, self.med, self.g1_cols)
            first = active.ball_round.to_numpy()[rows] == 1
            yv = np.empty(len(rows), int)
            if first.any():
                Ps = self.serve_P(active.hitter.to_numpy()[rows[first]])
                yv[first] = [rng.choice(N_TYPES, p=p) for p in Ps]
            if (~first).any():
                P = self.g1.predict(F[~first], num_iteration=self.g1.best_iteration)
                cs = P.cumsum(1); u = rng.random(len(P))[:, None]
                ys = np.minimum((u > cs).sum(1), N_TYPES - 1)
                if policy is not None:
                    pol = policy(active, rows[~first], P, F[~first])
                    if pol is not None:
                        ys = np.where(pol >= 0, pol, ys)
                yv[~first] = ys
            if force is not None and step == 0:
                yv = force[rows].astype(int)
            yc = active.columns.get_loc("y")
            active.iloc[rows, yc] = yv
            FE = F.copy(); FE["shot_now"] = shot_now(yv)
            if self.end_extra:
                from . import end_feats
                ext = end_feats.build(active, self.end_extra, self.mean_land).iloc[rows]
                FE = pd.concat([FE, ext.set_index(FE.index)], axis=1)
            PO = self.end.predict(FE[self.end_cols], num_iteration=self.end.best_iteration)
            ov = np.minimum((rng.random(len(rows))[:, None] > PO.cumsum(1)).sum(1), 3)
            active.iloc[rows, active.columns.get_loc("o")] = ov
            flip = _hitter_flip(active)
            S = hitter_frame_state(active, flip)[rows]
            A = self.bank.sample(S, yv, ov, rng)
            fl = flip[rows]
            lx, ly = _rot(A.lu.to_numpy(), A.lv.to_numpy(), fl)
            active.iloc[rows, active.columns.get_loc("landing_cx")] = lx
            active.iloc[rows, active.columns.get_loc("landing_cy")] = ly
            for c in ROW_COPY:
                active.iloc[rows, active.columns.get_loc(c)] = A[c].to_numpy()
            cont = (ov == 0) & (active.ball_round.to_numpy()[rows] < max_len)
            if (ov == 0).any() & (~cont).any():
                # length cap reached: end as an error by the hitter (rare)
                cap = (ov == 0) & ~cont
                active.iloc[rows[cap], active.columns.get_loc("o")] = 2
            new = active.iloc[rows[cont]].copy()
            if len(new):
                a = A[cont]; f = fl[cont]
                new["ball_round"] += 1
                new["hitter"], new["opponent"] = new.opponent.to_numpy(), new.hitter.to_numpy()
                new["score_hitter"], new["score_opponent"] = new.score_opponent.to_numpy(), new.score_hitter.to_numpy()
                new["hit_cx"], new["hit_cy"] = lx[cont], ly[cont]
                px, py = _rot(a.n_pu.to_numpy(), a.n_pv.to_numpy(), f)
                qx, qy = _rot(a.n_ou.to_numpy(), a.n_ov.to_numpy(), f)
                new["player_location_cx"], new["player_location_cy"] = px, py
                new["opponent_location_cx"], new["opponent_location_cy"] = qx, qy
                new["player_location_area"] = a.n_pl_area.to_numpy()
                new["opponent_location_area"] = a.n_op_area.to_numpy()
                new["hit_height"] = a.n_hit_height.to_numpy()
                gap = np.nan_to_num(a.n_gap.to_numpy(), nan=1.0)
                new["frame_num"] = new.frame_num.to_numpy() + gap * new.match.map(self.med).to_numpy()
                new["y"], new["o"] = UNKNOWN_ID, -1
                for c in ["landing_cx", "landing_cy"] + ROW_COPY:
                    new[c] = np.nan
                new["sim_step"] = step + 1
            ended = set(active.rally_id.to_numpy()[rows[~cont]])
            fin = active.rally_id.isin(ended).to_numpy()
            done.append(active[fin])
            active = pd.concat([active[~fin], new]).sort_values(["rally_id", "ball_round"], kind="stable") \
                .reset_index(drop=True)
            step += 1
        out = pd.concat(done, ignore_index=True).sort_values(["rally_id", "ball_round"], kind="stable")
        return out.reset_index(drop=True)


def rally_summary(d: pd.DataFrame) -> pd.DataFrame:
    """One row per rally: length, how it ended, who won (hitter of stroke 1 = server)."""
    g = d.groupby("rally_id", sort=False)
    last = g.tail(1).set_index("rally_id")
    out = pd.DataFrame({"length": g.size(), "end": last.o, "match": last.match})
    sw = np.where(last.o == 1, last.ball_round % 2 == 1, last.ball_round % 2 == 0).astype(float)
    out["server_won"] = np.where(last.o < 0, np.nan, sw)
    return out
