"""Rally tensors for the neural next-shot models.

Every stroke is described in its own hitter's frame: the court is turned 180 degrees when the
hitter stands on the far half, so the hitter is always on the near half (y > net) and left/right
keep their meaning for that player (a rotation, not a mirror, so forehand stays forehand).
Coordinates are scaled to about [-1, 1]: u = (x - 175) / 150, v = (y - 480) / 330.

Per stroke we keep two groups of fields:
  full     every raw field of the stroke (type, flags, heights, areas, hit/landing/positions).
           Used only for strokes BEFORE the target, as history.
  contact  what is known at the instant the target stroke is hit (mel, 2026-12-12): the
           hitter's and opponent's positions and the hit height. Never the target's own landing,
           backhand or around-head flags.

Token j of a rally = full(stroke j-1) + contact(stroke j) + context(stroke j). The model reads
the prediction for stroke j off token j, so causal attention gives it strokes 1..j-1 in full.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from ..data import N_TYPES, UNKNOWN_ID

NET_Y, MID_X = 480.0, 175.0
SX, SY = 150.0, 330.0
PTS = ["hit", "landing", "player_location", "opponent_location"]
AREAS = ["hit_area", "landing_area", "player_location_area", "opponent_location_area"]
N_AREA = 17  # 0 = missing, 1..16


def add_frames(d: pd.DataFrame) -> pd.DataFrame:
    """Add hitter-frame normalised coords (<pt>_u, <pt>_v) and the rally winner."""
    d = d.copy()
    # Which half each hitter stands on, per rally (sides only change between rallies).
    pv = d.player_location_cy.fillna(d.hit_cy)
    side = (pv > NET_Y).groupby([d.rally_id, d.hitter]).transform("mean")
    flip = (side < 0.5).to_numpy()  # hitter on far half -> rotate 180 degrees
    d["flip"] = flip
    for p in PTS:
        x, y = d[f"{p}_cx"].to_numpy(float), d[f"{p}_cy"].to_numpy(float)
        x = np.where(flip, 2 * MID_X - x, x); y = np.where(flip, 2 * NET_Y - y, y)
        d[f"{p}_u"], d[f"{p}_v"] = (x - MID_X) / SX, (y - NET_Y) / SY
    for c in ["backhand", "aroundhead", "flaw"]:
        d[c] = d[c].fillna(0).astype(int)
    for c in ["hit_height", "landing_height"] + AREAS:
        d[c] = d[c].fillna(0).astype(int)
    # rally winner (name), from the last stroke's getpoint_player
    last = d.groupby("rally_id").getpoint_player.last()
    na = d.groupby("rally_id").name_A.first(); nb = d.groupby("rally_id").name_B.first()
    win = pd.Series(np.where(last == "A", na, np.where(last == "B", nb, None)), index=last.index)
    d["rally_winner"] = d.rally_id.map(win)
    return d


FULL_CAT = ["y", "backhand", "aroundhead", "flaw", "hit_height", "landing_height"] + AREAS
FULL_CAT_SIZES = [N_TYPES + 1, 2, 2, 2, 3, 3] + [N_AREA] * 4
FULL_NUM = [f"{p}_{a}" for p in PTS for a in "uv"]  # 8, with 4 known flags
CON_CAT = ["hit_height", "player_location_area", "opponent_location_area"]
CON_CAT_SIZES = [3, N_AREA, N_AREA]
CON_NUM = ["player_location_u", "player_location_v", "opponent_location_u", "opponent_location_v"]


@dataclass
class Rally:
    rid: str
    match: str
    fold: int
    rally_idx: int          # order of the rally within its match
    full_cat: np.ndarray    # (n, len(FULL_CAT)) int
    full_num: np.ndarray    # (n, 8) float, nan -> 0
    full_known: np.ndarray  # (n, 4) known flag per point
    con_cat: np.ndarray
    con_num: np.ndarray
    con_known: np.ndarray   # (n, 2)
    ctx: np.ndarray         # (n, 6) float: ball_round, score_h, score_o, set, rally no, pressure
    hitter: np.ndarray      # (n,) str
    opponent: np.ndarray
    y: np.ndarray           # (n,) target type (UNKNOWN_ID for unknown)
    is_target: np.ndarray   # (n,) bool
    land: np.ndarray        # (n, 2) target landing (u, v), nan if unknown
    idx: np.ndarray         # (n,) row index in the stroke table
    winner: str | None
    dirn: np.ndarray | None = None  # (n,) call direction 0/1/2 of the target (rallychain/calls.py), -1 unknown


def pressure(sh, so):
    hi = np.maximum(sh, so)
    return np.stack([(hi >= 18).astype(float), ((sh >= 20) | (so >= 20)).astype(float),
                     ((sh >= 20) & (so >= 20)).astype(float), np.clip(sh - so, -6, 6) / 6], 1)


def build_rallies(d: pd.DataFrame, extra: pd.DataFrame | None = None) -> list[Rally]:
    """extra: optional per-stroke inputs (index = d.index), appended to ctx with known flags;
    NaN -> 0 + flag 0, so missing fields (video records) are masked the same way."""
    d = add_frames(d)
    from ..calls import labels as call_labels
    lab = call_labels(d)
    d["call_dir"] = np.where(d.is_target.to_numpy() & (lab["call"] >= 0), lab["dir"], -1)
    if extra is not None:
        ex = extra.loc[d.index].to_numpy(float)
        ex = np.concatenate([np.nan_to_num(ex), (~np.isnan(ex)).astype(float)], 1).astype(np.float32)
    order = d.groupby("match", sort=False).rally_id.apply(lambda s: list(dict.fromkeys(s)))
    ridx = {r: i for rs in order for i, r in enumerate(rs)}
    out = []
    for rid, g in d.groupby("rally_id", sort=False):
        num = g[FULL_NUM].to_numpy(float)
        known = ~np.isnan(num[:, ::2])
        cnum = g[CON_NUM].to_numpy(float)
        sh, so = g.score_hitter.to_numpy(float), g.score_opponent.to_numpy(float)
        ctx = np.concatenate([np.stack([np.minimum(g.ball_round, 40) / 20, sh / 21, so / 21,
                                        (g.set - 2) / 1.0, np.minimum(g.rally, 50) / 25], 1),
                              pressure(sh, so)], 1)
        if extra is not None:
            ctx = np.concatenate([ctx, ex[d.index.get_indexer(g.index)]], 1)
        out.append(Rally(
            rid=rid, match=g.match.iat[0], fold=int(g.fold.iat[0]), rally_idx=ridx[rid],
            full_cat=g[FULL_CAT].to_numpy(int), full_num=np.nan_to_num(num), full_known=known,
            con_cat=g[CON_CAT].to_numpy(int), con_num=np.nan_to_num(cnum),
            con_known=~np.isnan(cnum[:, ::2]), ctx=ctx.astype(np.float32),
            hitter=g.hitter.to_numpy(), opponent=g.opponent.to_numpy(),
            y=g.y.to_numpy(int), is_target=g.is_target.to_numpy(bool),
            land=g[["landing_u", "landing_v"]].to_numpy(float), idx=g.index.to_numpy(),
            winner=g.rally_winner.iat[0], dirn=g.call_dir.to_numpy(int)))
    return out


def collate(rs: list[Rally], player_ids: dict[str, int] | None = None) -> dict[str, torch.Tensor]:
    """Pad a list of rallies. Token j holds full(j-1); token 0 gets a 'start' marker."""
    B, T = len(rs), max(len(r.y) for r in rs)
    nf = len(FULL_CAT)
    b = {
        "prev_cat": torch.zeros(B, T, nf, dtype=torch.long),
        "prev_num": torch.zeros(B, T, 8), "prev_known": torch.zeros(B, T, 4),
        "has_prev": torch.zeros(B, T), "con_cat": torch.zeros(B, T, 3, dtype=torch.long),
        "con_num": torch.zeros(B, T, 4), "con_known": torch.zeros(B, T, 2),
        "ctx": torch.zeros(B, T, rs[0].ctx.shape[1]), "y": torch.full((B, T), -1, dtype=torch.long),
        "land": torch.zeros(B, T, 2), "land_known": torch.zeros(B, T, dtype=torch.bool),
        "pad": torch.ones(B, T, dtype=torch.bool), "hitter": torch.zeros(B, T, dtype=torch.long),
        "opponent": torch.zeros(B, T, dtype=torch.long),
        # the stroke's own full fields (for autoencoder targets / B's latent targets)
        "self_cat": torch.zeros(B, T, nf, dtype=torch.long), "self_num": torch.zeros(B, T, 8),
        "self_known": torch.zeros(B, T, 4), "dir": torch.full((B, T), -1, dtype=torch.long),
    }
    for i, r in enumerate(rs):
        n = len(r.y)
        b["pad"][i, :n] = False
        b["self_cat"][i, :n] = torch.from_numpy(r.full_cat)
        b["self_num"][i, :n] = torch.from_numpy(r.full_num).float()
        b["self_known"][i, :n] = torch.from_numpy(r.full_known).float()
        if n > 1:
            b["prev_cat"][i, 1:n] = b["self_cat"][i, :n - 1]
            b["prev_num"][i, 1:n] = b["self_num"][i, :n - 1]
            b["prev_known"][i, 1:n] = b["self_known"][i, :n - 1]
            b["has_prev"][i, 1:n] = 1
        b["con_cat"][i, :n] = torch.from_numpy(r.con_cat)
        b["con_num"][i, :n] = torch.from_numpy(r.con_num).float()
        b["con_known"][i, :n] = torch.from_numpy(r.con_known).float()
        b["ctx"][i, :n] = torch.from_numpy(r.ctx)
        yy = np.where(r.is_target, r.y, -1)
        b["y"][i, :n] = torch.from_numpy(yy)
        lk = ~np.isnan(r.land).any(1) & r.is_target
        b["land"][i, :n] = torch.from_numpy(np.nan_to_num(r.land)).float()
        b["land_known"][i, :n] = torch.from_numpy(lk)
        if r.dirn is not None:
            b["dir"][i, :n] = torch.from_numpy(r.dirn)
        if player_ids is not None:
            b["hitter"][i, :n] = torch.tensor([player_ids.get(h, 0) for h in r.hitter])
            b["opponent"][i, :n] = torch.tensor([player_ids.get(h, 0) for h in r.opponent])
    return b
