"""Load ShuttleSet + ShuttleSet22 into one clean stroke table.

Fixes applied here (see docs/leakage.md):
  * ShuttleSet22 repeats 8 ShuttleSet matches -> dedupe by normalised folder name.
  * roundscore_A/B is the score AFTER the rally -> replaced by the pre-rally score,
    taken from the previous rally of the same set (0-0 for the first rally).
  * player 'A' is the match winner -> A/B are replaced by hitter / opponent names,
    and the score is given from the hitter's point of view.
  * x/y are camera pixels -> mapped to the court frame with each match's homography
    (court x 25..325, y 150..810, net at y = 480).
  * Chinese labels -> the project's standard English shot names.
"""
from __future__ import annotations

import glob
import json
import os
import re

import numpy as np
import pandas as pd

DATA_ROOT = os.environ.get("RALLYCHAIN_DATA", os.path.expanduser("~/data/coachai-projects"))
SOURCES = {
    "ShuttleSet": "ShuttleSet/set",
    "ShuttleSet22": "CoachAI-Challenge-IJCAI2023/ShuttleSet22/set",
}

# Project-standard names (decided by mel, 2026-12-12). Order = class index.
SHOT_TYPES = [
    "short service", "long service", "net", "short return", "cross net", "push",
    "net kill", "lift", "long return", "drive", "driven flight", "back-court drive",
    "defensive return drive", "clear", "smash", "half smash", "drop", "passive drop",
]
ZH2EN = {
    "發短球": "short service", "發長球": "long service", "放小球": "net", "擋小球": "short return",
    "勾球": "cross net", "推球": "push", "撲球": "net kill", "挑球": "lift", "防守回挑": "long return",
    "平球": "drive", "小平球": "driven flight", "後場抽平球": "back-court drive",
    "防守回抽": "defensive return drive", "長球": "clear", "殺球": "smash", "點扣": "half smash",
    "切球": "drop", "過渡切球": "passive drop", "過度切球": "passive drop",  # misspelling in the data
    "未知球種": "unknown",
}
TYPE2ID = {t: i for i, t in enumerate(SHOT_TYPES)}
N_TYPES = len(SHOT_TYPES)
UNKNOWN_ID = N_TYPES  # input token only, never a target

WOMEN = {
    "Aakarshi KASHYAP", "Akane YAMAGUCHI", "An Se Young", "Busanan ONGBAMRUNGPHAN", "CHEN Yufei",
    "Carolina MARIN", "Evgeniya KOSETSKAYA", "Gregoria Mariska TUNJUNG", "HE Bingjiao",
    "Mia BLICHFELDT", "Michelle LI", "Neslihan YIGIT", "PUSARLA V. Sindhu", "Pornpawee CHOCHUWONG",
    "Ratchanok INTANON", "Supanida KATETHONG", "WANG Zhi Yi",
}


def norm_name(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _to_court(df: pd.DataFrame, H: np.ndarray | None) -> None:
    for p in ["hit", "landing", "player_location", "opponent_location"]:
        x, y = df[f"{p}_x"].to_numpy(float), df[f"{p}_y"].to_numpy(float)
        if H is None:
            df[f"{p}_cx"], df[f"{p}_cy"] = np.nan, np.nan
            continue
        q = H @ np.stack([x, y, np.ones_like(x)])
        df[f"{p}_cx"], df[f"{p}_cy"] = q[0] / q[2], q[1] / q[2]


TEST_UNLOCK = "RALLYCHAIN_UNLOCK_TEST"  # set to "final-test-run" only for the one final test run


def _locked_test() -> set[str]:
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return set(pd.read_csv(os.path.join(here, "splits", "test_matches.csv")).match)


def load_strokes(root: str = DATA_ROOT, include_test: bool = False) -> pd.DataFrame:
    """All strokes of the 80 dev matches. The 14 locked test matches are skipped before their
    files are read; include_test=True only works with $RALLYCHAIN_UNLOCK_TEST=final-test-run."""
    if include_test:
        assert os.environ.get(TEST_UNLOCK) == "final-test-run", \
            "the test set is locked (mel, 2026-12-11): only the final test run may load it"
    locked = set() if include_test else _locked_test()
    frames, seen = [], set()
    for src, rel in SOURCES.items():
        d = os.path.join(root, rel)
        m = pd.read_csv(f"{d}/match.csv")
        h = pd.read_csv(f"{d}/homography.csv")
        hom = {r.video: np.array(json.loads(r.homography_matrix)) for r in h.itertuples()}
        for r in m.itertuples():
            key = norm_name(r.video)
            if key in seen:
                continue
            seen.add(key)
            if key in locked:
                continue
            for f in sorted(glob.glob(f"{d}/{r.video}/set*.csv")):
                df = pd.read_csv(f)
                if df.empty:
                    continue
                df["set"] = int(re.findall(r"set(\d)", f)[-1])
                df["match"] = key
                df["source"] = src
                df["name_A"], df["name_B"] = r.winner, r.loser
                _to_court(df, hom.get(r.video))
                frames.append(df)
    d = pd.concat(frames, ignore_index=True)
    if not include_test:
        assert not set(d.match) & locked
    d = d.sort_values(["match", "set", "rally", "ball_round"]).reset_index(drop=True)
    d["ball_round"] = d["ball_round"].astype(int)

    d["shot"] = d["type"].map(ZH2EN)
    assert d["shot"].notna().all(), d.loc[d.shot.isna(), "type"].unique()
    d["y"] = d["shot"].map(TYPE2ID).fillna(UNKNOWN_ID).astype(int)

    d["rally_id"] = d["match"] + "_" + d["set"].astype(str) + "_" + d["rally"].astype(str)
    d["hitter"] = np.where(d.player == "A", d.name_A, d.name_B)
    d["opponent"] = np.where(d.player == "A", d.name_B, d.name_A)

    # pre-rally score: post-rally score of the previous rally in the same set
    r = d.groupby(["match", "set", "rally"], sort=True)[["roundscore_A", "roundscore_B"]].first()
    pre = r.groupby(level=[0, 1]).shift(1).fillna(0).astype(int)
    pre.columns = ["pre_A", "pre_B"]
    d = d.join(pre, on=["match", "set", "rally"])
    isA = d.player == "A"
    d["score_hitter"] = np.where(isA, d.pre_A, d.pre_B)
    d["score_opponent"] = np.where(isA, d.pre_B, d.pre_A)
    return d


def load_matches(path: str) -> pd.DataFrame:
    return pd.read_csv(path)
