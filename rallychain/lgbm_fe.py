"""Engineered LightGBM features for the G1 hillclimb (Dec 20). Built on top of lgbm_features.build.

Every block is causal at the 'contact' instant of the target stroke (mel, 2026-12-12): it uses
strokes < target in full, plus the target's contact fields (both players' positions, hit height).
Missing inputs stay NaN, so the same features work later on video records with holes.

Blocks (pass any subset as `blocks`):
  frame    every lagged / contact point also in the HITTER's frame (court rotated so the target's
           hitter is on the near half), plus a few distances (hitter to net, hitter to the landing
           point of stroke t, opponent to centre). Pure geometry of fields already used.
  rally    rally-so-far counts: strokes by type for each side, smashes/lifts/nets so far.
  memory   match memory: the hitter's own type mix in EARLIER rallies of this match (smoothed),
           and their reply mix to the same previous type. Only rallies before the current one.
  tempo    time between contacts (frame gaps, normalised by the match's median gap): flight time
           of stroke t and t-1. Known at contact; NOT in mel's agreed contact list -> flagged.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import N_TYPES
from .lgbm_features import build

NET_Y, MID_X = 480.0, 175.0
PACE = 30.0      # frames between hits before a match has 20 of them
PTS = ["hit", "landing", "player_location", "opponent_location"]


def _hitter_flip(d: pd.DataFrame) -> np.ndarray:
    """True where the target row's hitter stands on the far half (y < net) this rally. Video rows carry the side."""
    if "far" in d:
        return d.far.astype(bool).to_numpy()
    pv = d.player_location_cy.fillna(d.hit_cy)
    side = (pv > NET_Y).groupby([d.rally_id, d.hitter]).transform("mean")
    return (side < 0.5).to_numpy()


def _rot(x, y, flip):
    return np.where(flip, 2 * MID_X - x, x), np.where(flip, 2 * NET_Y - y, y)


def frame_block(d, g, flip, n_lags=3):
    X = pd.DataFrame(index=d.index)
    for k in range(1, n_lags + 1):
        sh = g[[f"{p}_c{a}" for p in PTS for a in "xy"]].shift(k)
        for p in PTS:
            u, v = _rot(sh[f"{p}_cx"].to_numpy(), sh[f"{p}_cy"].to_numpy(), flip)
            X[f"{p}_u_lag{k}"], X[f"{p}_v_lag{k}"] = u, v
    for p in ["player_location", "opponent_location"]:
        u, v = _rot(d[f"{p}_cx"].to_numpy(), d[f"{p}_cy"].to_numpy(), flip)
        X[f"{p}_u_now"], X[f"{p}_v_now"] = u, v
    X["hitter_to_net"] = X.player_location_v_now - NET_Y
    X["opp_to_net"] = NET_Y - X.opponent_location_v_now
    X["opp_off_centre"] = X.opponent_location_u_now - MID_X
    X["hitter_to_land1"] = np.hypot(X.player_location_u_now - X.landing_u_lag1,
                                    X.player_location_v_now - X.landing_v_lag1)
    X["land1_depth"] = X.landing_v_lag1 - NET_Y
    X["land1_side"] = X.landing_u_lag1 - MID_X
    X["hit1_depth"] = NET_Y - X.hit_v_lag1  # how deep the opponent was when they hit stroke t
    return X


GROUPS = {"attack": [14, 15, 6, 9, 10, 11], "net": [2, 3, 4, 5], "lift": [7, 8], "drop": [16, 17],
          "clear": [13], "def_drive": [12]}


def rally_block(d, g):
    X = pd.DataFrame(index=d.index)
    oh = pd.get_dummies(d.y.where(d.y < N_TYPES)).reindex(columns=range(N_TYPES), fill_value=0).astype(float)
    # strokes strictly before the target; the hitter's own = lags 2,4,..., the opponent's = 1,3,...
    par = g.cumcount() % 2  # parity of stroke index within the rally
    for name, ids in GROUPS.items():
        s = oh[ids].sum(1)
        for who, same in (("own", True), ("opp", False)):
            # cumulative count of strokes before row i with parity == (same ? par_i : 1-par_i)
            tot = []
            for p in (0, 1):
                c = (s * (par == p)).groupby(d.rally_id, sort=False).cumsum() - s * (par == p)
                tot.append(c)
            X[f"r_{who}_{name}"] = np.where((par == 0) == same, tot[0], tot[1])
    return X


def memory_block(d, alpha=5.0):
    """Hitter's type mix in earlier rallies of the same match, smoothed toward the match-so-far
    mix of both players; and their reply mix to the same previous type."""
    X = pd.DataFrame(index=d.index)
    tgt = (d.y < N_TYPES).to_numpy()
    y = d.y.to_numpy()
    prev = d.groupby("rally_id", sort=False).y.shift(1).fillna(-1).astype(int).to_numpy()
    out = np.full((len(d), N_TYPES), np.nan)
    outp = np.full((len(d), 6), np.nan)
    grp_of = np.zeros(N_TYPES + 1, int) - 1
    for gi, ids in enumerate(GROUPS.values()):
        grp_of[ids] = gi
    n_hist = np.zeros(len(d))
    for m, idx in d.groupby("match", sort=False).indices.items():
        sub = d.iloc[idx]
        rid = sub.rally_id.to_numpy()
        hit = sub.hitter.to_numpy()
        # rallies in order of appearance
        bounds = np.flatnonzero(np.r_[True, rid[1:] != rid[:-1]])
        cnt, cnt_all, rep = {}, np.zeros(N_TYPES), {}
        for bi, s in enumerate(bounds):
            e = bounds[bi + 1] if bi + 1 < len(bounds) else len(idx)
            rows = idx[s:e]
            # features from rallies before this one
            prior_all = (cnt_all + 1.0) / (cnt_all.sum() + N_TYPES)
            for r in rows:
                h = d.hitter.iat[r]
                c = cnt.get(h, np.zeros(N_TYPES))
                out[r] = (c + alpha * prior_all) / (c.sum() + alpha)
                n_hist[r] = c.sum()
                pr = prev[r]
                if pr >= 0:
                    rc = rep.get((h, grp_of[pr]), np.zeros(6))
                    outp[r] = (rc + 1.0) / (rc.sum() + 6)
            # then add this rally's strokes
            for r in rows:
                if tgt[r]:
                    h = d.hitter.iat[r]
                    cnt.setdefault(h, np.zeros(N_TYPES))[y[r]] += 1
                    cnt_all[y[r]] += 1
                    if prev[r] >= 0 and grp_of[y[r]] >= 0:
                        rep.setdefault((h, grp_of[prev[r]]), np.zeros(6))[grp_of[y[r]]] += 1
    for t in range(2, N_TYPES):  # serves never targets after stroke 1
        X[f"mem_t{t}"] = out[:, t]
    for gi, name in enumerate(GROUPS):
        X[f"mem_reply_{name}"] = outp[:, gi]
    X["mem_n"] = n_hist
    return X


def memory2_block(d, alpha=5.0, recent=8):
    """Extra match memory: reply mix to the exact previous type (18-way, smoothed toward the
    hitter's overall mix), the same mix over only the last `recent` rallies, and the opponent's
    overall mix. Earlier rallies only."""
    tgt = (d.y < N_TYPES).to_numpy()
    y = d.y.to_numpy()
    prev = d.groupby("rally_id", sort=False).y.shift(1).fillna(-1).astype(int).to_numpy()
    hit = d.hitter.to_numpy()
    rep = np.full((len(d), N_TYPES), np.nan)
    rec = np.full((len(d), N_TYPES), np.nan)
    opp = np.full((len(d), N_TYPES), np.nan)
    oppn = d.opponent.to_numpy()
    for m, idx in d.groupby("match", sort=False).indices.items():
        rid = d.rally_id.to_numpy()[idx]
        bounds = np.flatnonzero(np.r_[True, rid[1:] != rid[:-1]])
        own, rp, hist = {}, {}, []  # hist: per rally list of (hitter, y)
        for bi, s0 in enumerate(bounds):
            e = bounds[bi + 1] if bi + 1 < len(bounds) else len(idx)
            rows = idx[s0:e]
            rc = {}
            for hh, yy in [t for r_ in hist[-recent:] for t in r_]:
                rc.setdefault(hh, np.zeros(N_TYPES))[yy] += 1
            for r in rows:
                h = hit[r]
                base = own.get(h, np.zeros(N_TYPES))
                pri = (base + 1.0) / (base.sum() + N_TYPES)
                if prev[r] >= 0:
                    c = rp.get((h, prev[r]), np.zeros(N_TYPES))
                    rep[r] = (c + alpha * pri) / (c.sum() + alpha)
                c = rc.get(h, np.zeros(N_TYPES))
                rec[r] = (c + alpha * pri) / (c.sum() + alpha)
                o = own.get(oppn[r], np.zeros(N_TYPES))
                opp[r] = (o + 1.0) / (o.sum() + N_TYPES)
            cur = []
            for r in rows:
                if tgt[r]:
                    own.setdefault(hit[r], np.zeros(N_TYPES))[y[r]] += 1
                    if prev[r] >= 0:
                        rp.setdefault((hit[r], prev[r]), np.zeros(N_TYPES))[y[r]] += 1
                    cur.append((hit[r], y[r]))
            hist.append(cur)
    X = pd.DataFrame(index=d.index)
    for t in range(2, N_TYPES):
        X[f"mem2_rep_t{t}"] = rep[:, t]
        X[f"mem2_rec_t{t}"] = rec[:, t]
        X[f"mem2_opp_t{t}"] = opp[:, t]
    return X


def tempo_block(d, g):
    X = pd.DataFrame(index=d.index)
    if "far" in d:      # video: the match's pace up to this stroke, not the whole match's
        c = d.frame_num.groupby(d.rally_id, sort=False).diff().clip(1, 200)
        med = c.groupby(d.match, sort=False).transform(lambda s: s.expanding(20).median()).fillna(PACE)
    else:
        med = d.groupby("match").frame_num.transform(lambda s: s.diff().clip(1, 200).median())
    gap = g.frame_num.diff()
    gap = gap.where((gap > 0) & (gap < 300))
    X["tempo1"] = gap / med                       # flight time of stroke t (target contact - t contact)
    X["tempo2"] = gap.groupby(d.rally_id).shift(1) / med
    X["tempo3"] = gap.groupby(d.rally_id).shift(2) / med
    return X


def build_fe(d: pd.DataFrame, blocks=("frame",), base="contact", n_lags=3) -> pd.DataFrame:
    X = build(d, base, n_lags)
    g = d.groupby("rally_id", sort=False)
    parts = [X]
    if "frame" in blocks:
        parts.append(frame_block(d, g, _hitter_flip(d), n_lags))
    if "rally" in blocks:
        parts.append(rally_block(d, g))
    if "memory" in blocks:
        parts.append(memory_block(d))
    if "memory2" in blocks:
        parts.append(memory2_block(d))
    if "tempo" in blocks:
        parts.append(tempo_block(d, g))
    return pd.concat(parts, axis=1)


def nn_extra(d: pd.DataFrame, blocks=("rally", "memory", "tempo")) -> pd.DataFrame:
    """The engineered blocks as scaled per-stroke inputs for the neural models (NaN = missing)."""
    g = d.groupby("rally_id", sort=False)
    parts = []
    if "rally" in blocks:
        parts.append(rally_block(d, g) / 5.0)
    if "memory" in blocks:
        m = memory_block(d)
        m["mem_n"] = np.log1p(m.mem_n) / 6.0
        parts.append(m)
    if "memory2" in blocks:
        parts.append(memory2_block(d))
    if "tempo" in blocks:
        parts.append(tempo_block(d, g).clip(0, 4) / 2.0)
    if "fromlane" in blocks:  # lane the target is hit from + contact point (calls direction is relative to it)
        from .calls import from_lane
        from .nn.seq import add_frames
        f = add_frames(d)
        fl = from_lane(f)
        parts.append(pd.DataFrame({"fl_left": (fl == 0) * 1.0, "fl_centre": (fl == 1) * 1.0, "fl_right": (fl == 2) * 1.0,
                                   "hit_u_t": f.hit_u, "hit_v_t": f.hit_v}, index=d.index))
    return pd.concat(parts, axis=1).astype(float)


def player_block(d: pd.DataFrame, train_matches, tau=200.0) -> pd.DataFrame:
    """Shrunk player effect (HITinnes-style): the hitter's type mix over OTHER training matches,
    shrunk toward the training mix with weight n / (n + tau). A training row never sees its own
    match; a test row sees all training matches. Must be rebuilt per fold."""
    t = d[d.is_target & d.match.isin(train_matches)]
    C = pd.crosstab([t.hitter, t.match], t.y).reindex(columns=range(N_TYPES), fill_value=0)
    tot = C.groupby(level=0).sum()
    glob = tot.sum().to_numpy(float); glob = glob / glob.sum()
    H = tot.reindex(d.hitter).to_numpy(float)
    H = np.nan_to_num(H)
    own = C.reindex(pd.MultiIndex.from_arrays([d.hitter, d.match])).to_numpy(float)
    H = H - np.nan_to_num(own)
    n = H.sum(1, keepdims=True)
    mix = (H + tau * glob) / (n + tau)
    X = pd.DataFrame(mix[:, 2:], index=d.index, columns=[f"pl_t{k}" for k in range(2, N_TYPES)])
    X["pl_n"] = np.log1p(n[:, 0])
    return X
