"""Extra features for the rally-end model (row 1b). Causal at contact, like lgbm_fe.

  omem   outcome memory: in EARLIER rallies of this match, the hitter's winners and errors (out,
         net) per stroke played, overall and for the shot group being played now; the opponent's
         winners conceded per stroke. Smoothed toward tour rates.
  geo    where this shot is likely to go: the shot type's mean landing point in the hitter's
         frame (tour average over all 72 tuning matches; 18 x 2 numbers) and the opponent's
         distance to it, plus the hitter's stretch (distance to the contact point) x shot group.
Both blocks combine to e.g. "omem.geo".
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data import N_TYPES
from ..lgbm_fe import GROUPS, NET_Y, MID_X, _hitter_flip, _rot
from .end_model import outcome_labels

GRP = np.full(N_TYPES + 1, 6)
for _gi, _ids in enumerate(GROUPS.values()):
    GRP[_ids] = _gi


def omem_block(d: pd.DataFrame, a=20.0) -> pd.DataFrame:
    o = outcome_labels(d)
    y, hit, opp = d.y.to_numpy(), d.hitter.to_numpy(), d.opponent.to_numpy()
    tour = np.array([(o == k).mean() for k in (1, 2, 3)])
    out = np.full((len(d), 8), np.nan)
    rid_all = d.rally_id.to_numpy()
    for m, idx in d.groupby("match", sort=False).indices.items():
        rid = rid_all[idx]
        bounds = np.flatnonzero(np.r_[True, rid[1:] != rid[:-1]])
        S, G, C = {}, {}, {}  # S[h] = [n, w, out, net]; G[(h,grp)] same; C[o] = [n faced, winners conceded]
        for bi, s0 in enumerate(bounds):
            e = bounds[bi + 1] if bi + 1 < len(bounds) else len(idx)
            rows = idx[s0:e]
            for r in rows:
                s = S.get(hit[r], np.zeros(4)); g = G.get((hit[r], GRP[y[r]]), np.zeros(4))
                c = C.get(opp[r], np.zeros(2))
                out[r, :3] = (s[1:] + a * tour) / (s[0] + a)
                out[r, 3:6] = (g[1:] + a * tour) / (g[0] + a)
                out[r, 6] = (c[1] + a * tour[0]) / (c[0] + a)
                out[r, 7] = np.log1p(s[0])
            for r in rows:
                if o[r] < 0 or y[r] >= N_TYPES:
                    continue
                v = np.zeros(4); v[0] = 1
                if o[r] > 0:
                    v[o[r]] = 1
                S[hit[r]] = S.get(hit[r], np.zeros(4)) + v
                G[(hit[r], GRP[y[r]])] = G.get((hit[r], GRP[y[r]]), np.zeros(4)) + v
                C[opp[r]] = C.get(opp[r], np.zeros(2)) + np.array([1, o[r] == 1])
    cols = ["om_w", "om_out", "om_net", "om_g_w", "om_g_out", "om_g_net", "om_opp_conceded", "om_n"]
    return pd.DataFrame(out, index=d.index, columns=cols)


_MEAN_LAND: dict = {}


def type_mean_landing(d: pd.DataFrame) -> np.ndarray:
    """(19, 2) mean landing point per shot type in the hitter's frame (u, v); row 18 = overall."""
    flip = _hitter_flip(d)
    u, v = _rot(d.landing_cx.to_numpy(), d.landing_cy.to_numpy(), flip)
    t = pd.DataFrame({"y": d.y.to_numpy(), "u": u, "v": v}).dropna()
    M = t.groupby("y")[["u", "v"]].mean().reindex(range(N_TYPES + 1))
    return M.fillna(t[["u", "v"]].mean()).to_numpy()


def geo_block(d: pd.DataFrame, mean_land: np.ndarray | None = None) -> pd.DataFrame:
    if mean_land is None:
        key = (id(d), len(d))
        if key not in _MEAN_LAND:
            _MEAN_LAND.clear(); _MEAN_LAND[key] = type_mean_landing(d)
        mean_land = _MEAN_LAND[key]
    flip = _hitter_flip(d)
    g = d.groupby("rally_id", sort=False)
    pu, pv = _rot(d.player_location_cx.to_numpy(), d.player_location_cy.to_numpy(), flip)
    ou, ov = _rot(d.opponent_location_cx.to_numpy(), d.opponent_location_cy.to_numpy(), flip)
    cu, cv = _rot(g.landing_cx.shift(1).fillna(d.hit_cx).to_numpy(), g.landing_cy.shift(1).fillna(d.hit_cy).to_numpy(), flip)
    yy = np.minimum(d.y.to_numpy(), N_TYPES)
    lu, lv = mean_land[yy, 0], mean_land[yy, 1]
    X = pd.DataFrame(index=d.index)
    X["exp_land_u"], X["exp_land_v"] = lu, lv
    X["opp_to_exp_land"] = np.hypot(ou - lu, ov - lv)
    X["opp_to_exp_land_v"] = ov - lv
    X["stretch"] = np.hypot(pu - cu, pv - cv)
    X["contact_depth"] = cv - NET_Y
    X["contact_side"] = cu - MID_X
    X["shot_group"] = pd.Categorical(GRP[yy], categories=range(7))
    return X


def build(d: pd.DataFrame, extra: str, mean_land=None) -> pd.DataFrame:
    parts = []
    for b in extra.split("."):
        if b == "omem":
            parts.append(omem_block(d))
        elif b == "geo":
            parts.append(geo_block(d, mean_land))
        else:
            raise ValueError(b)
    return pd.concat(parts, axis=1)
