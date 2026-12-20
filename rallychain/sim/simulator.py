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
    phase = np.minimum(d.ball_round.to_numpy(), 3).astype(float)   # serve / return / rally
    return np.stack([cu, cv, pu, pv, ou, ov, phase], 1)


class AnalogBank:
    """Real transitions of the training matches, indexed by (type, outcome)."""

    def __init__(self, d: pd.DataFrame, med: pd.Series, k: int = 10, w=STATE_W, rel=False,
                 nan_far=False, phase=False):
        from sklearn.neighbors import NearestNeighbors
        d = d.reset_index(drop=True)
        self.k, self.w, self.rel, self.nan_far, self.phase = k, w, rel, nan_far, phase
        flip = _hitter_flip(d)
        S = self._state(hitter_frame_state(d, flip))
        self.mu = np.nanmean(S, 0); self.sd = np.nanstd(S, 0)
        if rel:
            w = np.r_[w, 1.0, 1.0]
        if phase:
            w = np.r_[w, 3.0]
        self.w = w
        Z = self._z(S)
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
        # for stitching: the bank row's successor in the same real rally, and its (type, outcome)
        rid = d.rally_id.to_numpy()
        self.succ = np.where(np.r_[rid[1:] == rid[:-1], False], np.arange(len(d)) + 1, -1)
        self.succ[self.succ >= 0] = np.where(ok[self.succ[self.succ >= 0]], self.succ[self.succ >= 0], -1)
        self.by, self.bo, self.bh = d.y.to_numpy(), d.o.to_numpy(), d.hitter.to_numpy()
        self.Z, self.ok = Z, ok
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

    def enable_match_lookup(self, d: pd.DataFrame):
        """For a bank built on ALL rows: index rows by match and by the rally's order in the match,
        so a simulated rally can draw on EARLIER real rallies of its own match (match conditions:
        court calibration, these two players' footwork and tempo today)."""
        d = d.reset_index(drop=True)
        first = d.groupby("rally_id", sort=False).head(1)
        order = pd.Series(first.groupby("match").cumcount().to_numpy(), index=first.rally_id.to_numpy())
        self.rorder = d.rally_id.map(order).to_numpy()
        self.rorder_of = order
        self.bmatch = d.match.to_numpy()
        self.by_match = {m: np.asarray(ix) for m, ix in d.groupby("match").indices.items()}

    def sample_match(self, S, y, o, match, real_rid, rng, kmin=3):
        """Pick among the k nearest same-type-and-outcome strokes of earlier rallies of the same
        match; -1 where fewer than kmin exist."""
        Z = self._z(self._state(S))
        pick = np.full(len(S), -1)
        ro = pd.Series(real_rid).map(self.rorder_of).to_numpy()
        for i in range(len(S)):
            ix = self.by_match.get(match[i])
            if ix is None:
                continue
            c = ix[(self.rorder[ix] < ro[i]) & (self.by[ix] == y[i]) & (self.bo[ix] == o[i]) & self.ok[ix]]
            if len(c) < kmin:
                continue
            dist = ((self.Z[c] - Z[i]) ** 2).sum(1)
            nn = c[np.argsort(dist)[:self.k]]
            pick[i] = nn[rng.integers(0, len(nn))]
        return pick

    def _state(self, S):
        """Columns 0-5 geometry, 6 phase. rel: add the contact point relative to the hitter (reach /
        backhand side). phase: keep the serve / return / rally phase (weight 3 after scaling)."""
        G = S[:, :6]
        if self.rel:
            G = np.c_[G, S[:, 0] - S[:, 2], S[:, 1] - S[:, 3]]
        if self.phase:
            G = np.c_[G, S[:, 6]]
        return G

    def _z(self, S):
        Z = (S - self.mu) / self.sd
        # nan_far: a missing field only matches a missing field (else missing = average, a hub)
        Z = np.where(np.isnan(S), 8.0 if self.nan_far else 0.0, Z)
        return Z * self.w

    def sample(self, S: np.ndarray, y: np.ndarray, o: np.ndarray, rng, prev=None, stitch=0.0,
               hitters=None, player=False) -> tuple[pd.DataFrame, np.ndarray]:
        """prev: bank row used for each rally's previous stroke (-1 none). stitch: probability of
        continuing that real rally (its next stroke) when it has the same type and outcome.
        player: look first among the same hitter's strokes (if >= k of them)."""
        Z = self._z(self._state(S))
        pick = np.full(len(S), -1)
        if prev is not None and stitch > 0:
            nxt = np.where(prev >= 0, self.succ[np.maximum(prev, 0)], -1)
            okn = (nxt >= 0)
            okn[okn] &= (self.by[nxt[okn]] == y[okn]) & (self.bo[nxt[okn]] == o[okn])
            okn &= rng.random(len(S)) < stitch
            pick[okn] = nxt[okn]
        todo = pick < 0
        if player and hitters is not None:
            for h in set(hitters[todo].tolist()):
                for yy, oo in set(zip(y[todo & (hitters == h)].tolist(), o[todo & (hitters == h)].tolist())):
                    key = ("p", h, yy, oo)
                    if key not in self.groups:
                        sel = np.flatnonzero((self.bh == h) & (self.by == yy) & (self.bo == oo) & self.ok)
                        self.groups[key] = sel
                        if len(sel) >= self.k:
                            from sklearn.neighbors import NearestNeighbors
                            self.nn[key] = NearestNeighbors(n_neighbors=self.k).fit(self.Z[sel])
                    if len(self.groups[key]) < self.k:
                        continue
                    m = np.flatnonzero(todo & (hitters == h) & (y == yy) & (o == oo))
                    _, nb = self.nn[key].kneighbors(Z[m])
                    pick[m] = self.groups[key][nb[np.arange(len(m)), rng.integers(0, nb.shape[1], len(m))]]
            todo = pick < 0
        for yy, oo in set(zip(y[todo].tolist(), o[todo].tolist())):
            m = np.flatnonzero(todo & (y == yy) & (o == oo))
            for key in (("t", yy, oo), ("g", int(self.grp[yy]), oo), ("o", oo)):
                if key in self.groups and len(self.groups[key]) >= min(self.k, 5):
                    break
            idx = self.groups[key]
            _, nb = self.nn[key].kneighbors(Z[m])
            choice = nb[np.arange(len(m)), rng.integers(0, nb.shape[1], len(m))]
            pick[m] = idx[choice]
        return self.payload.iloc[pick].reset_index(drop=True), pick


def _inner_es(matches, seed):
    tm = np.unique(matches)
    rng = np.random.default_rng(seed)
    return set(rng.choice(tm, max(1, len(tm) // 10), replace=False))


class FoldModels:
    """Everything the simulator needs, fit on the training matches of one fold."""

    def __init__(self, d: pd.DataFrame, test_fold: int, seed: int = 0, threads: int = 4,
                 end_blocks=FE5, end_extra=None, end_params=None, g1_blocks=FE5, k=10,
                 state_w=None, rel=False, nan_far=False, phase=False, stitch=0.0, player=False,
                 match_bank=False, len_calib=False, cache_key=None):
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
        import os
        cpath = None
        if cache_key:
            os.makedirs("results/sim/cache", exist_ok=True)
            cpath = f"results/sim/cache/{cache_key}_f{test_fold}_s{seed}_{'+'.join(g1_blocks)}_{end_extra}_{end_params}"
        prm = dict(PARAMS, **REG, seed=seed, num_threads=threads)
        if cpath and os.path.exists(cpath + ".g1"):
            self.g1 = lgb.Booster(model_file=cpath + ".g1")
        else:
            self.g1 = lgb.train(prm, lgb.Dataset(X[fit & t], d.y[fit & t]), 4000,
                            valid_sets=[lgb.Dataset(X[es & t], d.y[es & t])],
                            callbacks=[lgb.early_stopping(50, verbose=False)])
            if cpath:
                self.g1.save_model(cpath + ".g1", num_iteration=self.g1.best_iteration)
        XE = X.copy(); XE["shot_now"] = shot_now(d.y)
        self.end_extra = end_extra
        if end_extra:
            from . import end_feats
            self.mean_land = end_feats.type_mean_landing(d[tr])
            XE = pd.concat([XE, end_feats.build(d, end_extra, self.mean_land)], axis=1)
        self.end_cols = list(XE.columns)
        e = d.is_end_target.to_numpy()
        prm = dict(END_PARAMS, **(end_params or {}), seed=seed, num_threads=threads)
        if cpath and os.path.exists(cpath + ".end"):
            self.end = lgb.Booster(model_file=cpath + ".end")
        else:
            self.end = lgb.train(prm, lgb.Dataset(XE[fit & e], d.o[fit & e]), 4000,
                                 valid_sets=[lgb.Dataset(XE[es & e], d.o[es & e])],
                                 callbacks=[lgb.early_stopping(50, verbose=False)])
            if cpath:
                self.end.save_model(cpath + ".end", num_iteration=self.end.best_iteration)
        # serve type | server, shrunk to the tour mix
        s = d[tr & (d.ball_round == 1).to_numpy() & (d.y < N_TYPES).to_numpy()]
        self.serve_glob = np.bincount(s.y, minlength=N_TYPES) + 0.5
        self.serve_glob = self.serve_glob / self.serve_glob.sum()
        self.serve_cnt = {h: np.bincount(g.y, minlength=N_TYPES) for h, g in s.groupby("hitter")}
        self.stitch, self.player = stitch, player
        self.mbank = None
        if match_bank:
            # earlier rallies of the simulated rally's own match (real, already observed)
            self.mbank = AnalogBank(d, self.med, k=k, w=STATE_W if state_w is None else np.asarray(state_w),
                                    rel=rel, nan_far=nan_far, phase=phase)
            self.mbank.enable_match_lookup(d)
        self.bank = AnalogBank(d[tr], self.med, k=k, w=STATE_W if state_w is None else np.asarray(state_w), rel=rel,
                               nan_far=nan_far, phase=phase)
        self.X_real, self.XE_real = X, XE
        self.end_scale = None
        if len_calib:
            rows = d.match.isin(es_m).to_numpy() if len_calib == "es" else tr
            self._calibrate_length(d, rows, seed, n=600 if len_calib == "es" else 2500)

    def _calibrate_length(self, d, es_rows, seed, n=600, iters=2):
        """Closed-loop calibration: small errors in P(rally ends) compound over a simulated rally.
        On rallies of the inner early-stopping matches ("es": part of the training folds, never used
        to grow trees; small) or of all training matches ("train": in-sample, 2500 rallies), scale P(winner) and P(error) so simulated mean length and error share match
        the real ones. Two multipliers, fixed-point iterations."""
        real = d[es_rows]
        real = real[real.groupby("rally_id").o.transform("last") >= 0]
        rids = real.rally_id.unique()
        rng = np.random.default_rng(seed + 777)
        rids = rng.choice(rids, min(n, len(rids)), replace=False)
        real = real[real.rally_id.isin(rids)]
        rs = rally_summary(real)
        L, E = rs.length.mean(), (rs.end >= 2).mean()
        st = real.groupby("rally_id", sort=False).head(1)
        self.end_scale = np.ones(3)
        for _ in range(iters):
            S = self.simulate(st, np.random.default_rng(seed + 778), n_rep=2)
            ss = rally_summary(S)
            Ls, Es = ss.length.mean(), (ss.end >= 2).mean()
            c = Ls / L
            self.end_scale *= np.array([c * (1 - E) / (1 - Es), c * E / Es, c * E / Es])
        self.calib = dict(real_len=float(L), real_err=float(E), scale=self.end_scale.tolist())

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
        cur["analog"] = -1
        force = None
        if force_first is not None:
            ff = force_first if isinstance(force_first, pd.Series) else \
                pd.Series(np.asarray(force_first), index=base._sid[last].to_numpy())
            force = cur.rally_id.str.rsplit("#s", n=1).str[0].map(ff).to_numpy()
        cur = cur[SIM_COLS + ["sim_step", "analog"]].copy()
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
            if self.end_scale is not None:
                PO = PO.copy()
                PO[:, 1:] *= self.end_scale
                PO[:, 1:] = np.minimum(PO[:, 1:], 0.98 * PO[:, 1:] / np.maximum(PO[:, 1:].sum(1, keepdims=True), 0.98))
                PO[:, 0] = 1 - PO[:, 1:].sum(1)
            ov = np.minimum((rng.random(len(rows))[:, None] > PO.cumsum(1)).sum(1), 3)
            active.iloc[rows, active.columns.get_loc("o")] = ov
            flip = _hitter_flip(active)
            S = hitter_frame_state(active, flip)[rows]
            prev = active.groupby("rally_id", sort=False).analog.shift(1).fillna(-1).astype(int).to_numpy()[rows]
            A, pk = self.bank.sample(S, yv, ov, rng, prev=prev, stitch=self.stitch,
                                     hitters=active.hitter.to_numpy()[rows], player=self.player)
            if self.mbank is not None:
                mp = self.mbank.sample_match(S, yv, ov, active.match.to_numpy()[rows],
                                             active.mem_rid.to_numpy()[rows], rng)
                use = mp >= 0
                if use.any():
                    A.loc[use] = self.mbank.payload.iloc[mp[use]].to_numpy()
                    pk = np.where(use, -2, pk)   # -2: drawn from the match bank (no stitching)
            active.iloc[rows, active.columns.get_loc("analog")] = pk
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
                new["frame_num"] = np.round(new.frame_num.to_numpy() + gap * new.match.map(self.med).to_numpy())
                new["y"], new["o"] = UNKNOWN_ID, -1
                for c in ["landing_cx", "landing_cy"] + ROW_COPY:
                    new[c] = np.nan
                new["sim_step"] = step + 1
                new["analog"] = -1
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
