"""Locked test set + 5-fold CV by match on the 80 development matches.

Test set (locked by mel 2026-12-11): the 14 latest matches, in splits/test_matches.csv.
Folds: 16 dev matches each, men's/women's and years spread across folds.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .data import WOMEN

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLIT_DIR = os.path.join(HERE, "splits")


def test_matches() -> set[str]:
    return set(pd.read_csv(os.path.join(SPLIT_DIR, "test_matches.csv")).match)


def make_folds(n_folds: int = 5, seed: int = 0) -> pd.DataFrame:
    m = pd.read_csv(os.path.join(SPLIT_DIR, "matches.csv"))
    m = m[~m.match.isin(test_matches())].copy()
    m["womens"] = m.winner.isin(WOMEN)
    m["year"] = m.date.str[:4].astype(int)
    rng = np.random.default_rng(seed)
    m["r"] = rng.random(len(m))
    m = m.sort_values(["womens", "year", "r"]).reset_index(drop=True)
    m["fold"] = np.arange(len(m)) % n_folds  # round-robin within the sorted strata
    return m[["match", "date", "womens", "fold"]]


def load_folds() -> pd.DataFrame:
    p = os.path.join(SPLIT_DIR, "cv_folds.csv")
    if not os.path.exists(p):
        make_folds().to_csv(p, index=False)
    return pd.read_csv(p)
