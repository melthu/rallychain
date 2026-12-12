"""Next-shot task: for every stroke t+1 >= 2 with a known type, predict its type
from strokes 1..t of the same rally."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import UNKNOWN_ID, load_strokes
from .splits import load_folds, test_matches


def dev_strokes() -> pd.DataFrame:
    d = load_strokes()
    test = test_matches()
    d = d[~d.match.isin(test)].copy()  # the 14 locked test matches never enter this table
    folds = load_folds().set_index("match").fold
    d["fold"] = d.match.map(folds).astype(int)
    d["is_target"] = (d.ball_round >= 2) & (d.y != UNKNOWN_ID)
    return d.reset_index(drop=True)


def rally_sequences(d: pd.DataFrame) -> list[np.ndarray]:
    return [g.y.to_numpy() for _, g in d.groupby("rally_id", sort=False)]
