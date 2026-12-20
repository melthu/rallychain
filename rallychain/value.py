"""Rally win-probability (value) models and shot values (goal 2: best shot).

State s_t = the moment the hitter of stroke t meets the shuttle ("at contact", mel 2026-12-12):
  * strokes 1..t-1 of the rally (types, where they were hit from, where they landed)
  * stroke t's contact point (= where stroke t-1 landed), hit height, both players' positions
  * context: stroke number, set, rally number, pre-rally score from the hitter's side, player ids
Action a_t = stroke t's shot type (optionally + where it lands = execution).
Label y_t = 1 if the hitter of stroke t wins the rally.

Leaks kept out (docs/leakage.md): A/B (A = match winner), post-rally roundscore, outcome fields,
server == 3, and stroke t's own landing / backhand / around-head in the state.

Coordinates are put in the hitter's frame: the court is rotated 180 degrees when the hitter is on
the far side, so the hitter always stands at positive depth.
  lat   = x - 175          (left/right; + = the hitter's right as they face the net, if the
                            camera looks from behind the near player)
  depth = y - 480          (+ = hitter's half, metres ~ units * 0.0203; back line ~ +330)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import N_TYPES, SHOT_TYPES, UNKNOWN_ID
from .tasks import dev_strokes

CX, NET = 175.0, 480.0
UNIT_M = 6.7 / 330.0  # half-court length 6.70 m over 330 court units

POINTS = ["hit", "landing", "player_location", "opponent_location"]


def load_value_table(d: pd.DataFrame | None = None) -> pd.DataFrame:
    """d: a stroke table with a fold column (default: dev_strokes(), the 72 tuning matches)."""
    d = dev_strokes() if d is None else d
    d = d[d.groupby("rally_id").getpoint_player.transform("last").notna()].copy()
    win_by = d.groupby("rally_id").getpoint_player.transform("last")
    d["win"] = (d.player == win_by).astype(int)  # this stroke's hitter wins the rally
    d = d.reset_index(drop=True)
    n = d.groupby("rally_id").ball_round.transform("max")
    d["rally_len"] = n
    d["to_end"] = n - d.ball_round  # diagnostics only, never a feature
    d["is_last"] = d.to_end == 0

    # Which side is the hitter on? Own position at contact, else contact point.
    side_y = d.player_location_cy.fillna(d.hit_cy)
    near = side_y > NET
    s = np.where(near, 1.0, -1.0)
    for p in POINTS:
        d[f"{p}_lat"] = s * (d[f"{p}_cx"] - CX)
        d[f"{p}_dep"] = s * (d[f"{p}_cy"] - NET)

    g = d.groupby("rally_id", sort=False)
    # contact point = where the previous stroke landed (identical to hit_xy in 100% of rows)
    d["c_lat"] = g.landing_lat.shift(1) * -1  # previous stroke is in the opponent's frame
    d["c_dep"] = g.landing_dep.shift(1) * -1
    d["c_lat"] = d.c_lat.fillna(d.hit_lat)
    d["c_dep"] = d.c_dep.fillna(d.hit_dep)
    d["dist_to_contact"] = np.hypot(d.player_location_lat - d.c_lat, d.player_location_dep - d.c_dep)
    d["score_diff"] = d.score_hitter - d.score_opponent
    d["score_max"] = np.maximum(d.score_hitter, d.score_opponent)
    for k in (1, 2, 3):
        d[f"prev{k}"] = g.y.shift(k)
    # previous stroke: where the opponent hit it from (in the hitter's frame) and how high it landed
    d["prev1_hit_lat"] = -g.hit_lat.shift(1)
    d["prev1_hit_dep"] = -g.hit_dep.shift(1)
    d["prev1_land_h"] = g.landing_height.shift(1)
    d["prev1_backhand"] = g.backhand.shift(1)
    d["prev2_land_lat"] = g.landing_lat.shift(2)
    d["prev2_land_dep"] = g.landing_dep.shift(2)
    d["shot_id"] = d.y
    # next row's index inside the rally (for TD targets)
    d["next_idx"] = d.index.to_series().groupby(d.rally_id).shift(-1).fillna(-1).astype(int)
    return d


STATE = [
    "ball_round", "set", "rally", "score_hitter", "score_opponent", "score_diff", "score_max",
    "player_location_lat", "player_location_dep", "opponent_location_lat", "opponent_location_dep",
    "c_lat", "c_dep", "hit_height", "dist_to_contact",
    "prev1", "prev2", "prev3", "prev1_hit_lat", "prev1_hit_dep", "prev1_land_h", "prev1_backhand",
    "prev2_land_lat", "prev2_land_dep",
]
IDS = ["hitter", "opponent"]
ACTION = ["shot_id"]
EXEC = ["landing_lat", "landing_dep", "landing_height"]
CAT = ["prev1", "prev2", "prev3", "shot_id", "hitter", "opponent"]


def design(d: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    X = d[cols].copy()
    for c in cols:
        if c in ("prev1", "prev2", "prev3", "shot_id"):
            X[c] = pd.Categorical(X[c], categories=list(range(N_TYPES + 1)))
        elif c in IDS:
            X[c] = X[c].astype("category")
    return X


SHOT_NAMES = SHOT_TYPES + ["unknown"]
