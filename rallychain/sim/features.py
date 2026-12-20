"""Causal features for simulated rallies, identical to lgbm_fe.build_fe on real data.

The rally-local blocks (raw lags, frame, rally, tempo) are computed by lgbm_fe itself on a table
of simulated prefixes. The two match-memory blocks depend on EARLIER rallies of the match, which
in a simulation stay real: MatchMemory replays the real strokes once, keeps a snapshot of the
counts at the start of every rally, and answers queries (rally, hitter, opponent, previous type)
with the same formulas as lgbm_fe.memory_block / memory2_block. tests: scripts/sim/check_features.py.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from ..data import N_TYPES
from ..lgbm_fe import GROUPS, _hitter_flip, frame_block, rally_block
from ..lgbm_features import build

GRP_OF = np.full(N_TYPES + 1, -1)
for _gi, _ids in enumerate(GROUPS.values()):
    GRP_OF[_ids] = _gi
FE5 = ("frame", "rally", "memory", "memory2", "tempo")


class MatchMemory:
    def __init__(self, d: pd.DataFrame, alpha=5.0, recent=8):
        self.alpha, self.recent = alpha, recent
        self.snap: dict[str, dict] = {}
        tgt = (d.y < N_TYPES).to_numpy()
        y, hit = d.y.to_numpy(), d.hitter.to_numpy()
        prev = d.groupby("rally_id", sort=False).y.shift(1).fillna(-1).astype(int).to_numpy()
        rid_all = d.rally_id.to_numpy()
        for m, idx in d.groupby("match", sort=False).indices.items():
            rid = rid_all[idx]
            bounds = np.flatnonzero(np.r_[True, rid[1:] != rid[:-1]])
            cnt, cnt_all, rep = {}, np.zeros(N_TYPES), {}       # memory_block state
            own, rp, hist = {}, {}, []                           # memory2_block state
            for bi, s0 in enumerate(bounds):
                e = bounds[bi + 1] if bi + 1 < len(bounds) else len(idx)
                rows = idx[s0:e]
                rc = {}
                for hh, yy in [t for r_ in hist[-recent:] for t in r_]:
                    rc.setdefault(hh, np.zeros(N_TYPES))[yy] += 1
                self.snap[rid[s0]] = dict(cnt=copy.deepcopy(cnt), cnt_all=cnt_all.copy(),
                                          rep=copy.deepcopy(rep), own=copy.deepcopy(own),
                                          rp=copy.deepcopy(rp), rc=rc)
                cur = []
                for r in rows:
                    if tgt[r]:
                        h = hit[r]
                        cnt.setdefault(h, np.zeros(N_TYPES))[y[r]] += 1
                        cnt_all[y[r]] += 1
                        if prev[r] >= 0 and GRP_OF[y[r]] >= 0:
                            rep.setdefault((h, GRP_OF[prev[r]]), np.zeros(6))[GRP_OF[y[r]]] += 1
                        own.setdefault(h, np.zeros(N_TYPES))[y[r]] += 1
                        if prev[r] >= 0:
                            rp.setdefault((h, prev[r]), np.zeros(N_TYPES))[y[r]] += 1
                        cur.append((h, y[r]))
                hist.append(cur)

    def query(self, rally_id, hitter, opponent, prev) -> np.ndarray:
        """Features in the column order of memory_block then memory2_block."""
        s, a = self.snap[rally_id], self.alpha
        z = np.zeros(N_TYPES)
        prior_all = (s["cnt_all"] + 1.0) / (s["cnt_all"].sum() + N_TYPES)
        c = s["cnt"].get(hitter, z)
        mem = (c + a * prior_all) / (c.sum() + a)
        if prev >= 0:
            rc = s["rep"].get((hitter, GRP_OF[prev]), np.zeros(6))
            reply = (rc + 1.0) / (rc.sum() + 6)
        else:
            reply = np.full(6, np.nan)
        base = s["own"].get(hitter, z)
        pri = (base + 1.0) / (base.sum() + N_TYPES)
        if prev >= 0:
            c2 = s["rp"].get((hitter, prev), z)
            rep2 = (c2 + a * pri) / (c2.sum() + a)
        else:
            rep2 = np.full(N_TYPES, np.nan)
        c3 = s["rc"].get(hitter, z)
        rec = (c3 + a * pri) / (c3.sum() + a)
        o = s["own"].get(opponent, z)
        opp = (o + 1.0) / (o.sum() + N_TYPES)
        m2 = np.stack([rep2[2:], rec[2:], opp[2:]], 1).ravel()  # mem2_rep_t, mem2_rec_t, mem2_opp_t interleaved
        return np.r_[mem[2:], reply, c.sum(), m2]


def memory_columns():
    cols = [f"mem_t{t}" for t in range(2, N_TYPES)] + [f"mem_reply_{n}" for n in GROUPS] + ["mem_n"]
    for t in range(2, N_TYPES):
        cols += [f"mem2_rep_t{t}", f"mem2_rec_t{t}", f"mem2_opp_t{t}"]
    return cols


def tempo_feats(d: pd.DataFrame, g, med: pd.Series) -> pd.DataFrame:
    X = pd.DataFrame(index=d.index)
    gap = g.frame_num.diff()
    gap = gap.where((gap > 0) & (gap < 300))
    X["tempo1"] = gap / med
    X["tempo2"] = gap.groupby(d.rally_id).shift(1) / med
    X["tempo3"] = gap.groupby(d.rally_id).shift(2) / med
    return X


def match_tempo_median(d: pd.DataFrame) -> pd.Series:
    """Per match, as lgbm_fe.tempo_block (computed on the REAL match)."""
    return d.groupby("match").frame_num.apply(lambda s: s.diff().clip(1, 200).median())


def sim_features(sim: pd.DataFrame, rows: np.ndarray, mem: MatchMemory, med: pd.Series,
                 columns: list[str]) -> pd.DataFrame:
    """fe5 features for the rows `rows` (positional) of the simulated prefixes table `sim`.
    sim must be sorted by rally then stroke and have every field the real table has; the rows
    being predicted carry y = UNKNOWN (not yet chosen) and NaN landing fields. Optional column
    mem_rid = the REAL rally whose match memory a simulated rally uses (default rally_id)."""
    X = build(sim, "contact", 3)
    g = sim.groupby("rally_id", sort=False)
    parts = [X, frame_block(sim, g, _hitter_flip(sim), 3), rally_block(sim, g)]
    parts.append(tempo_feats(sim, g, sim.match.map(med)))
    F = pd.concat(parts, axis=1).iloc[rows]
    prev = g.y.shift(1).fillna(-1).astype(int).to_numpy()[rows]
    mrid = (sim.mem_rid if "mem_rid" in sim else sim.rally_id).to_numpy()[rows]
    M = np.stack([mem.query(r, h, o, p) for r, h, o, p in
                  zip(mrid, sim.hitter.to_numpy()[rows],
                      sim.opponent.to_numpy()[rows], prev)])
    F = pd.concat([F, pd.DataFrame(M, index=F.index, columns=memory_columns())], axis=1)
    return F[columns]
