"""Known difference: lgbm_fe._hitter_flip decides the hitter's side from the WHOLE rally (a
mean over future strokes too); a simulation sees only the prefix. Rare (rallies where the recorded
side flips), reported as mismatching rows.

Check that sim_features (prefix table + MatchMemory) reproduces lgbm_fe.build_fe exactly on real
rallies: features at every stroke of 300 random rallies, computed with the stroke's own fields
blanked as in a simulation (y unknown, landing NaN)."""
import os, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from rallychain.data import UNKNOWN_ID
from rallychain.lgbm_fe import build_fe
from rallychain.sim.features import FE5, MatchMemory, match_tempo_median, sim_features
from rallychain.tasks import dev_strokes

d = dev_strokes()
ref = build_fe(d, FE5)
mem, med = MatchMemory(d), match_tempo_median(d)
rng = np.random.default_rng(0)
rids = rng.choice(d.rally_id.unique(), 300, replace=False)
worst = 0.0
for k in range(1, 8):
    sub = d[d.rally_id.isin(rids) & (d.ball_round <= k)].copy()
    cur = (sub.ball_round == k).to_numpy()
    sub.loc[cur, "y"] = UNKNOWN_ID
    for c in ["landing_cx", "landing_cy", "landing_height", "landing_area", "flaw", "backhand", "aroundhead"]:
        sub.loc[cur, c] = np.nan
    rows = np.flatnonzero(cur)
    F = sim_features(sub, rows, mem, med, list(ref.columns))
    R = ref.loc[sub.index[rows]]
    enc = lambda s: s.astype(str).map(hash).astype(float) if s.dtype.name == "category" else s.astype(float)
    a, b = F.apply(enc), R.apply(enc)
    bad = ~(np.isclose(a.to_numpy(), b.to_numpy(), equal_nan=True))
    if bad.any():
        cols = a.columns[bad.any(0)]
        print("stroke", k, "MISMATCH in", list(cols)[:6], "rows", bad.any(1).sum(), "/", len(rows))
    worst = max(worst, bad.mean())
print("mismatch fraction", worst)
