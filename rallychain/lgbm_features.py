"""Raw-field feature table for LightGBM. No hand-engineered features: every column is a
dataset field (after the leak fixes in data.py), copied from stroke t, t-1, t-2.

Feature sets (see docs/leakage.md for why each exists):
  strict     fields of strokes <= t, but not stroke t's landing (prediction made as stroke t is hit)
  default    fields of strokes <= t incl. stroke t's landing = where the next hitter meets the shuttle
  contact    default + the next hitter's and opponent's positions and hit height at the moment of
             contact (target row's player/opponent location, hit_height)
  leaky      contact + the target stroke's own backhand / around-head flags (demonstrates a leak)
"""
from __future__ import annotations

import pandas as pd

LAG_FIELDS = [
    "y", "aroundhead", "backhand", "hit_height", "hit_area", "hit_cx", "hit_cy",
    "landing_height", "landing_area", "landing_cx", "landing_cy",
    "player_location_area", "player_location_cx", "player_location_cy",
    "opponent_location_area", "opponent_location_cx", "opponent_location_cy", "flaw",
]
LANDING = ["landing_height", "landing_area", "landing_cx", "landing_cy"]
CONTEXT = ["ball_round", "rally", "set", "score_hitter", "score_opponent", "hitter", "opponent"]
CONTACT = ["player_location_area", "player_location_cx", "player_location_cy",
           "opponent_location_area", "opponent_location_cx", "opponent_location_cy", "hit_height"]
LEAKY = ["backhand", "aroundhead"]
CATEGORICAL = ["hitter", "opponent"] + [f"y_lag{k}" for k in (1, 2, 3)]


def build(d: pd.DataFrame, feature_set: str = "default", n_lags: int = 3) -> pd.DataFrame:
    g = d.groupby("rally_id", sort=False)
    X = pd.DataFrame(index=d.index)
    for c in CONTEXT:
        X[c] = d[c]
    for k in range(1, n_lags + 1):
        sh = g[LAG_FIELDS].shift(k)
        for c in LAG_FIELDS:
            if feature_set == "strict" and k == 1 and c in LANDING:
                continue
            X[f"{c}_lag{k}"] = sh[c]
    if feature_set in ("contact", "leaky"):
        for c in CONTACT:
            X[f"{c}_now"] = d[c]
    if feature_set == "leaky":
        for c in LEAKY:
            X[f"{c}_now"] = d[c]
    for c in CATEGORICAL:
        if c in X:
            X[c] = X[c].astype("category")
    for c in ["y_lag1", "y_lag2", "y_lag3"]:
        if c in X:
            X[c] = X[c].cat.set_categories(range(19))
    return X


# LightGBM settings shared by scripts/run_lgbm.py and the eval harness (rallychain/eval/models.py)
from .data import N_TYPES  # noqa: E402
PARAMS = dict(objective="multiclass", num_class=N_TYPES, learning_rate=0.05, num_leaves=31,
              min_data_in_leaf=40, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
              lambda_l2=1.0, cat_smooth=10, verbose=-1, num_threads=3, seed=0)
REG = dict(learning_rate=0.03, num_leaves=15, min_data_in_leaf=100, lambda_l2=5.0, cat_smooth=50,
           cat_l2=20, min_data_per_group=200, max_cat_threshold=16)
