"""Engineered features for the G2 hillclimb: V(s) = P(the hitter of stroke t wins the rally).

State = the moment stroke t's hitter meets the shuttle (same instant as G1 'contact').
Blocks (any subset, on top of value.STATE):
  frame    hitter-frame lags + distances (lgbm_fe.frame_block)
  rally    rally-so-far type-group counts per side (lgbm_fe.rally_block)
  tempo    flight time of the opponent's last shot and the two before, / match median
           (mel, Dec 20: allowed; never the target shot's own flight time)
  vmem     match memory of OUTCOMES, earlier rallies of this match only: hitter's smoothed share of
           points so far (all sets), sets won diff, hitter's winner / error rate per rally, hitter's
           share of long rallies (>= 9 strokes) won, hitter's win rate as server / receiver.
  serve    hitter is the server (stroke number odd) + rally-so-far length parity is implicit.
No player ids, no outcome fields (flaw, win/lose reason) of any stroke.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .lgbm_fe import _hitter_flip, frame_block, rally_block, tempo_block
from .value import STATE, design


def vmem_block(d: pd.DataFrame, a: float = 4.0) -> pd.DataFrame:
    """d = value table (has win, rally_len). Rallies are processed in match order."""
    X = pd.DataFrame(index=d.index, dtype=float)
    cols = ["vm_pts_share", "vm_n", "vm_winner_rate", "vm_error_rate", "vm_long_share",
            "vm_srv_share", "vm_opp_winner_rate", "vm_opp_error_rate", "vm_sets_diff"]
    out = np.full((len(d), len(cols)), np.nan)
    for m, idx in d.groupby("match", sort=False).indices.items():
        sub = d.iloc[idx]
        rid = sub.rally_id.to_numpy()
        bounds = np.flatnonzero(np.r_[True, rid[1:] != rid[:-1]])
        stats: dict = {}  # player -> counters
        sets_won: dict = {}
        cur_set, set_pts = None, {}
        for bi, s in enumerate(bounds):
            e = bounds[bi + 1] if bi + 1 < len(bounds) else len(idx)
            rows = idx[s:e]
            st = d.set.iat[rows[0]]
            if cur_set is not None and st != cur_set and set_pts:
                w = max(set_pts, key=set_pts.get)
                sets_won[w] = sets_won.get(w, 0) + 1
                set_pts = {}
            cur_set = st
            players = [d.hitter.iat[rows[0]], d.opponent.iat[rows[0]]]
            server = d.hitter.iat[rows[0]]
            for r in rows:
                h, o = d.hitter.iat[r], d.opponent.iat[r]
                sh, so = stats.get(h, {}), stats.get(o, {})
                n = sh.get("n", 0)
                won = sh.get("won", 0)
                long_n, long_w = sh.get("long_n", 0), sh.get("long_w", 0)
                is_srv = h == server
                srv_n, srv_w = sh.get(("sn", is_srv), 0), sh.get(("sw", is_srv), 0)
                out[r] = [(won + a * .5) / (n + a), n,
                          (sh.get("winners", 0) + a * .3) / (n + a), (sh.get("errors", 0) + a * .3) / (n + a),
                          (long_w + a * .5) / (long_n + a), (srv_w + a * .5) / (srv_n + a),
                          (so.get("winners", 0) + a * .3) / (n + a), (so.get("errors", 0) + a * .3) / (n + a),
                          sets_won.get(h, 0) - sets_won.get(o, 0)]
            # update with this rally's outcome
            last = rows[-1]
            lh = d.hitter.iat[last]
            winner = lh if d.win.iat[last] == 1 else d.opponent.iat[last]
            set_pts[winner] = set_pts.get(winner, 0) + 1
            L = d.rally_len.iat[last]
            for p in players:
                sp = stats.setdefault(p, {})
                w = int(p == winner)
                sp["n"] = sp.get("n", 0) + 1
                sp["won"] = sp.get("won", 0) + w
                if L >= 9:
                    sp["long_n"] = sp.get("long_n", 0) + 1
                    sp["long_w"] = sp.get("long_w", 0) + w
                k = p == server
                sp[("sn", k)] = sp.get(("sn", k), 0) + 1
                sp[("sw", k)] = sp.get(("sw", k), 0) + w
            # last stroke's hitter won -> a winner by them; lost -> an error / out by them
            sl = stats[lh]
            if d.win.iat[last] == 1:
                sl["winners"] = sl.get("winners", 0) + 1
            else:
                sl["errors"] = sl.get("errors", 0) + 1
    for i, c in enumerate(cols):
        X[c] = out[:, i]
    return X


def stretch_block(d: pd.DataFrame, g) -> pd.DataFrame:
    """How stretched each player is at contact: distance from their position to the contact point
    over the incoming flight time (frames, / match median gap). Own now, the opponent's at the
    stroke they just hit (lag 1), own at the previous own stroke (lag 2)."""
    X = pd.DataFrame(index=d.index)
    tb = tempo_block(d, g)
    dist = d.dist_to_contact * 0.0203  # metres
    t1 = tb.tempo1.clip(0.3, 3)
    X["st_dist_m"] = dist
    X["st_speed"] = dist / t1
    X["st_lat_off"] = (d.c_lat - d.player_location_lat).abs()
    X["st_dep_off"] = d.c_dep - d.player_location_dep
    X["st_opp_from_base"] = d.opponent_location_dep.abs() * -1 + 0  # depth of opponent (hitter frame, negative half)
    X["st_opp_off_centre"] = d.opponent_location_lat.abs()
    for k, nm in ((1, "opp"), (2, "own")):
        X[f"st_speed_{nm}"] = X.st_speed.groupby(d.rally_id).shift(k)
        X[f"st_dist_{nm}"] = X.st_dist_m.groupby(d.rally_id).shift(k)
    X["st_speed_diff"] = X.st_speed - X.st_speed_opp
    return X


def build_value_fe(d: pd.DataFrame, blocks=()) -> pd.DataFrame:
    parts = [design(d, STATE)]
    g = d.groupby("rally_id", sort=False)
    if "frame" in blocks:
        parts.append(frame_block(d, g, _hitter_flip(d)))
    if "rally" in blocks:
        parts.append(rally_block(d, g))
    if "tempo" in blocks:
        parts.append(tempo_block(d, g).drop(columns=[]))
    if "vmem" in blocks:
        parts.append(vmem_block(d))
    if "stretch" in blocks:
        parts.append(stretch_block(d, g))
    if "vmemlite" in blocks:
        parts.append(vmem_block(d, a=20.0)[["vm_pts_share"]].rename(columns={"vm_pts_share": "vm_pts_share20"}))
    if "serve" in blocks:
        parts.append(pd.DataFrame({"hitter_serves": (d.ball_round % 2 == 1).astype(float)}, index=d.index))
    X = pd.concat(parts, axis=1)
    return X.loc[:, ~X.columns.duplicated()]


def rally_results(d: pd.DataFrame) -> pd.DataFrame:
    """One row per rally: match, winner, loser (from the value table)."""
    last = d[d.is_last]
    w = np.where(last.win == 1, last.hitter, last.opponent)
    l = np.where(last.win == 1, last.opponent, last.hitter)
    return pd.DataFrame({"match": last.match.values, "winner": w, "loser": l})


def bt_strength(res: pd.DataFrame, C: float = 0.05) -> dict:
    """Bradley-Terry strengths (logit of P(win a rally)) from rally results, L2-shrunk to 0."""
    from scipy.sparse import csr_matrix
    from sklearn.linear_model import LogisticRegression
    players = sorted(set(res.winner) | set(res.loser))
    ix = {p: i for i, p in enumerate(players)}
    n = len(res)
    rows = np.r_[np.arange(n), np.arange(n), np.arange(n, 2 * n), np.arange(n, 2 * n)]
    wi, li = res.winner.map(ix).to_numpy(), res.loser.map(ix).to_numpy()
    cols = np.r_[wi, li, wi, li]
    vals = np.r_[np.ones(n), -np.ones(n), -np.ones(n), np.ones(n)]
    A = csr_matrix((vals, (rows, cols)), shape=(2 * n, len(players)))
    y = np.r_[np.ones(n), np.zeros(n)]
    m = LogisticRegression(C=C, fit_intercept=False, max_iter=1000).fit(A, y)
    return dict(zip(players, m.coef_[0]))


def strength_feature(d: pd.DataFrame, tr: np.ndarray, te: np.ndarray, C: float = 0.05,
                     k_inner: int = 4, seed: int = 0) -> np.ndarray:
    """Cross-fitted hitter-minus-opponent BT strength. Test rows: fit on all training matches.
    Training rows: fit on the other inner folds of training matches (no row sees its own match)."""
    out = np.full(len(d), np.nan)
    res = rally_results(d)
    trm = np.unique(d.match.to_numpy()[tr])
    s = bt_strength(res[res.match.isin(trm)], C)
    f = lambda idx, st: d.hitter.iloc[idx].map(st).fillna(0).to_numpy() - d.opponent.iloc[idx].map(st).fillna(0).to_numpy()
    out[np.flatnonzero(te)] = f(np.flatnonzero(te), s)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(trm)
    for k in range(k_inner):
        hold = set(perm[k::k_inner])
        st = bt_strength(res[res.match.isin(trm) & ~res.match.isin(hold)], C)
        idx = np.flatnonzero(tr & d.match.isin(hold).to_numpy())
        out[idx] = f(idx, st)
    return out
