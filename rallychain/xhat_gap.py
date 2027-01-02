"""Next shot on video x̂ vs on ShuttleSet labels: the video gap (Dec 21).

Same model, same matches, same folds, same targets; only the INPUT records change.
Targets are always the ShuttleSet label of stroke t (type, and landing point in the ShuttleSet court
frame), for every label stroke t >= 2 with a known type, so a stroke the video missed is still scored.

Three input arms:
  labels        ShuttleSet label records (as in the G1 climb).
  labels_vf     ShuttleSet labels with the fields video cannot give blanked (scores, hit/landing
                height, backhand, around-head, area codes, flaw): isolates the cost of missing fields.
  xhat          perception x̂ only (out-of-fold). History of target t = the x̂ hits of the same rally
                that come before it. The target's contact fields (both players' feet) come from the
                x̂ hit matched to it in time (+-3 frames, greedy nearest, as the G6 scorer). A label
                stroke with no matched x̂ hit gets a placeholder row: history = x̂ hits before its label
                frame, contact fields and contact time missing, hitter = the other player of the last
                x̂ hit. Placeholders never enter another target's history (built one per rally per
                round), so the model is never told that a missed hit happened.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import N_TYPES, TYPE2ID, UNKNOWN_ID
from .eval.scorers import match_strokes

M_PER_UNIT = 6.7 / 330.0
VIDEO_MISSING = ["score_hitter", "score_opponent", "hit_height", "landing_height", "aroundhead",
                 "backhand", "hit_area", "landing_area", "player_location_area",
                 "opponent_location_area", "flaw"]
PTS = ["hit", "landing", "player_location", "opponent_location"]


def label_table(split: str, matches, label_shift: dict | None = None) -> pd.DataFrame:
    """Label strokes of `matches` (tuning matches only). label_shift: match -> frames added to the label
    frame_num before matching to x̂ (only if the x̂ clock is the corrected label clock)."""
    from .tasks import dev_strokes
    d = dev_strokes(split)
    d = d[d.match.isin(set(matches))].reset_index(drop=True)
    for m, k in (label_shift or {}).items():
        d.loc[d.match == m, "frame_num"] += k
    return d


F3_PREFIX = "f3_"  # every 3D flight column of the x̂ export (perception/flight3d.py COLS)
F3_LAST_ONLY = ("f3_ends_net", "f3_med_px_toland")  # say something only about a rally's last flight: never an input


def f3_lags(t: pd.DataFrame, n_lags: int = 2) -> pd.DataFrame:
    """3D flight features of the strokes BEFORE the target (lag 1 = the incoming flight, whose end
    height is the target's contact height). Never the target's own flight: its fit sees the outgoing
    trajectory, which would leak the target's type. A target the video missed (no hit frame) has no lag 1
    flight either, since that fit runs on past the missed hit (blanked from Dec 24 on)."""
    cols = [c for c in t.columns if c.startswith(F3_PREFIX) and c not in F3_LAST_ONLY]
    unseen = t.frame_num.isna().to_numpy()
    X = pd.DataFrame(index=t.index)
    sh = t.groupby("rally_id", sort=False)[cols]
    for k in range(1, n_lags + 1):
        s = sh.shift(k)
        for c in cols:
            X[f"{c}_lag{k}"] = s[c].mask(unseen) if k == 1 else s[c]
    return X


def blank_video_missing(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    for c in VIDEO_MISSING:
        d[c] = np.nan
    return d


def _xhat_rows(x: pd.DataFrame, lab: pd.DataFrame) -> pd.DataFrame:
    """x̂ hits as stroke records with the label table's columns (video-missing fields blank)."""
    names = lab.groupby("match")[["name_A", "name_B"]].first()
    r = pd.DataFrame({"match": x.match, "set": x.set, "rally": x.rally, "frame_num": x.frame.astype(float),
                      "hitter": x.hitter})
    nA, nB = names.name_A.reindex(x.match).to_numpy(), names.name_B.reindex(x.match).to_numpy()
    r["opponent"] = np.where(x.hitter.to_numpy() == nA, nB, nA)
    r["y"] = x.type.map(TYPE2ID).fillna(UNKNOWN_ID).astype(int).to_numpy()
    r["far"] = (x.side == "far").to_numpy()
    for p in PTS:
        r[f"{p}_cx"], r[f"{p}_cy"] = x[f"{p}_cx"].to_numpy(), x[f"{p}_cy"].to_numpy()
    for c in VIDEO_MISSING:
        r[c] = np.nan
    for c in x.columns:
        if c.startswith(F3_PREFIX):
            r[c] = x[c].to_numpy(float)
    r["rally_id"] = r.match + "_" + r.set.astype(str) + "_" + r.rally.astype(str)
    return r


def _order(t: pd.DataFrame) -> pd.DataFrame:
    """Rallies in label order, strokes by (key); ball_round = position among rows of the rally."""
    t = t.sort_values(["match", "set", "rally", "key"], kind="stable").reset_index(drop=True)
    t["ball_round"] = t.groupby("rally_id").cumcount() + 1
    return t


def xhat_features(lab: pd.DataFrame, x: pd.DataFrame, build) -> tuple[pd.DataFrame, dict]:
    """Feature rows aligned to lab's target rows (index = lab index), built from x̂ only.
    build(table) -> feature DataFrame on table.index. Returns (X, stats)."""
    xr = _xhat_rows(x, lab)
    xr["key"] = xr.frame_num
    xr["lab_idx"] = -1
    tgt = lab[lab.is_target]
    # match x̂ hits to label strokes per rally
    matched, missed = {}, []  # lab idx -> position in xr ; list of (lab idx, rally_id, frame)
    xg = {k: g for k, g in xr.groupby("rally_id", sort=False)}
    for rid, g in lab.groupby("rally_id", sort=False):
        p = xg.get(rid)
        pairs = match_strokes(list(p.frame_num), list(g.frame_num), 3) if p is not None else []
        mj = {j: i for i, j in pairs}
        for j, (li, row) in enumerate(g.iterrows()):
            if not row.is_target:
                continue
            if j in mj:
                matched[li] = p.index[mj[j]]
            else:
                missed.append((li, rid, float(row.frame_num)))
    xr.loc[list(matched.values()), "lab_idx"] = list(matched.keys())
    base = _order(xr)
    F = build(base)
    X = pd.DataFrame(index=lab.index, columns=F.columns, dtype=float)
    sel = base.lab_idx >= 0
    Xm = F.loc[sel]
    Xm.index = base.lab_idx[sel].to_numpy()
    out = [Xm]
    # placeholders for missed label strokes, one per rally per round
    miss = pd.DataFrame(missed, columns=["lab_idx", "rally_id", "frame"])
    miss["round"] = miss.groupby("rally_id").cumcount()
    for k in range(int(miss["round"].max()) + 1 if len(miss) else 0):
        mk = miss[miss["round"] == k]
        ph = lab.loc[mk.lab_idx, ["match", "set", "rally", "rally_id"]].copy()
        ph["key"] = mk.frame.to_numpy() - 0.5  # history = x̂ hits strictly before the label frame
        ph["lab_idx"] = mk.lab_idx.to_numpy()
        ph["frame_num"] = np.nan
        ph["y"] = UNKNOWN_ID
        for p in PTS:
            ph[f"{p}_cx"] = ph[f"{p}_cy"] = np.nan
        for c in VIDEO_MISSING:
            ph[c] = np.nan
        ph["hitter"] = ph["opponent"] = np.nan
        t = _order(pd.concat([xr, ph], ignore_index=True))
        # hitter of a placeholder = the other player of the previous x̂ hit in the rally
        is_ph = t.lab_idx.isin(ph.lab_idx) & t.frame_num.isna()
        prev_h = t.groupby("rally_id").hitter.shift(1)
        prev_o = t.groupby("rally_id").opponent.shift(1)
        t["far"] = t.far.astype(object).where(~is_ph, ~t.groupby("rally_id").far.shift(1).fillna(True).astype(bool)).astype(bool)
        t.loc[is_ph, "hitter"] = prev_o[is_ph]
        t.loc[is_ph, "opponent"] = prev_h[is_ph]
        Fk = build(t)
        Xk = Fk.loc[is_ph]
        Xk.index = t.lab_idx[is_ph].to_numpy()
        out.append(Xk)
    Xall = pd.concat(out)
    assert not Xall.index.duplicated().any()
    X = Xall.reindex(tgt.index)
    stats = dict(n_targets=int(len(tgt)), matched=len(matched), missed=len(missed),
                 x_hits=int(len(xr)), false_hits=int(len(xr) - (base.lab_idx >= 0).sum()))
    return X, stats


def land_err_m(px, py, tx, ty):
    return np.hypot(px - tx, py - ty) * M_PER_UNIT
