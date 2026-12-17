"""Next-shot task: for every stroke t+1 >= 2 with a known type, predict its type
from strokes 1..t of the same rally.

dev_strokes() returns the 72 TUNING matches only, with the fold of split A (or $RALLYCHAIN_SPLIT /
split=). The 8 canary matches come only from canary_strokes(); the 14 test matches never load.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import UNKNOWN_ID, load_strokes
from .splits import assert_no_canary, assert_no_test, canary_matches, load_folds

_CACHE: dict = {}


def _all_dev() -> pd.DataFrame:
    if "d" not in _CACHE:
        _CACHE["d"] = load_strokes()  # test matches are skipped inside the loader
    d = _CACHE["d"].copy()
    assert_no_test(d.match)
    d["is_target"] = (d.ball_round >= 2) & (d.y != UNKNOWN_ID)
    return d


def dev_strokes(split: str | None = None) -> pd.DataFrame:
    folds = load_folds(split)
    d = _all_dev()
    d = d[d.match.isin(set(folds.match))].copy()
    assert_no_canary(d.match)
    d["fold"] = d.match.map(folds.set_index("match").fold).astype(int)
    d.attrs["split"] = folds.attrs["split"]
    return d.reset_index(drop=True)


def canary_strokes() -> pd.DataFrame:
    """Only for scripts/eval/canary_check.py: models are fit on all 72 tuning matches and scored here."""
    d = _all_dev()
    d = d[d.match.isin(canary_matches())].copy()
    assert d.match.nunique() == 8
    d["fold"] = -1
    return d.reset_index(drop=True)


def rally_sequences(d: pd.DataFrame) -> list[np.ndarray]:
    return [g.y.to_numpy() for _, g in d.groupby("rally_id", sort=False)]
