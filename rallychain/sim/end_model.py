"""Rally-end (outcome) model, eval row 1b: for each stroke, given the shot the hitter plays (intent)
and the state at contact, P(outcome) over

    0 continue   the opponent gets to it (rally goes on)
    1 winner     lands in untouched, or the opponent lets it drop misjudging it out
    2 out        the hitter hits it out (4 rule faults are merged here)
    3 net        into the net or not over it

Labels come from the last stroke of each rally (lose_reason of that stroke's hitter, checked
against getpoint_player: 99.6% agree). Rallies without a recorded winner: the last stroke is
unlabelled (-1), earlier strokes are 'continue'.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data import N_TYPES

OUTCOMES = ["continue", "winner", "out", "net"]
N_OUT = 4
LOSE2OUT = {"對手落地致勝": 1, "落點判斷失誤": 1, "對手落地判斷失誤": 1,
            "出界": 2, "犯規": 2, "掛網": 3, "未過網": 3}


def outcome_labels(d: pd.DataFrame) -> np.ndarray:
    last = (d.groupby("rally_id", sort=False).ball_round.transform("max") == d.ball_round).to_numpy()
    o = np.zeros(len(d), int)
    lab = d.lose_reason.map(LOSE2OUT)
    o[last] = lab[last].fillna(-1).astype(int).to_numpy()
    # 'opponent landed misjudgement' (7 rows) means the HITTER lost: an error, count as out
    o[last & (d.lose_reason == "對手落地判斷失誤").to_numpy()] = 2
    return o


def end_table(d: pd.DataFrame) -> pd.DataFrame:
    """Stroke table with outcome `o` and row filter `is_end_target` (known type and outcome)."""
    d = d.copy()
    d["o"] = outcome_labels(d)
    d["is_end_target"] = (d.o >= 0) & (d.y < N_TYPES)
    return d


def shot_now(y) -> pd.Categorical:
    return pd.Categorical(np.asarray(y), categories=list(range(N_TYPES + 1)))
