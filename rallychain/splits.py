"""Match roles and CV folds (Dec 17 spec).

Roles of the 94 matches:
  test    14 latest matches, LOCKED by mel 2026-12-11 (splits/test_matches.csv). Never loaded:
          data.load_strokes skips their files unless the final-test unlock is set.
  canary   8 dev matches held out of CV and training (splits/canary_matches.csv, picked Dec 17).
          Only scripts/eval/canary_check.py reads them, every 10 accepted changes.
  tune    the other 72. All tuning, CV and model choice happens here.

Two fold assignments of the 72 tuning matches, both 5 folds, stratified women's/men's x year:
  A (seed 0)  the main split every run is scored on.
  B (seed 1)  a reshuffled second split; a change is only accepted if B agrees (accept.py).
Written once to splits/folds.csv (match, date, womens, year, fold_a, fold_b) so the folds never drift.
The 80-match folds used before Dec 17 are kept in splits/legacy/cv_folds_80.csv for reference.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLIT_DIR = os.path.join(HERE, "splits")
FOLDS_CSV = os.path.join(SPLIT_DIR, "folds.csv")
N_FOLDS = 5
SPLIT_SEEDS = {"A": 0, "B": 1}


def test_matches() -> set[str]:
    return set(pd.read_csv(os.path.join(SPLIT_DIR, "test_matches.csv")).match)


def canary_matches() -> set[str]:
    return set(pd.read_csv(os.path.join(SPLIT_DIR, "canary_matches.csv")).match)


def all_matches() -> pd.DataFrame:
    from .data import WOMEN
    m = pd.read_csv(os.path.join(SPLIT_DIR, "matches.csv"))
    m["womens"] = m.winner.isin(WOMEN)
    m["year"] = m.date.str[:4].astype(int)
    test, canary = test_matches(), canary_matches()
    m["role"] = np.where(m.match.isin(test), "test", np.where(m.match.isin(canary), "canary", "tune"))
    return m


def _assign(m: pd.DataFrame, seed: int, n_folds: int = N_FOLDS) -> np.ndarray:
    """Random order within each women's/men's x year stratum, then one round-robin from a seeded
    start fold, continuing across strata so fold sizes differ by at most one match."""
    rng = np.random.default_rng(seed)
    m = m.assign(r=rng.random(len(m)))
    m = m.sort_values(["womens", "year", "r"])
    fold = pd.Series(0, index=m.index)
    k = int(rng.integers(n_folds))
    for _, g in m.groupby(["womens", "year"], sort=True):
        for i in g.index:
            fold[i] = k % n_folds
            k += 1
    return fold.reindex(m.index.sort_values()).to_numpy()


def make_folds() -> pd.DataFrame:
    m = all_matches()
    m = m[m.role == "tune"].reset_index(drop=True)
    for name, seed in SPLIT_SEEDS.items():
        m[f"fold_{name.lower()}"] = _assign(m, seed)
    return m[["match", "date", "womens", "year"] + [f"fold_{s.lower()}" for s in SPLIT_SEEDS]]


def load_folds(split: str | None = None) -> pd.DataFrame:
    """Tuning matches with a `fold` column for the chosen split (A by default, or $RALLYCHAIN_SPLIT)."""
    split = (split or os.environ.get("RALLYCHAIN_SPLIT", "A")).upper()
    if not os.path.exists(FOLDS_CSV):
        make_folds().to_csv(FOLDS_CSV, index=False)
    f = pd.read_csv(FOLDS_CSV)
    assert len(f) == 72 and not set(f.match) & (test_matches() | canary_matches()), \
        "folds.csv must hold exactly the 72 tuning matches"
    f["fold"] = f[f"fold_{split.lower()}"]
    f.attrs["split"] = split
    return f


def assert_no_test(matches) -> None:
    """Call on any table before fitting or scoring: the locked test matches must never appear."""
    bad = set(matches) & test_matches()
    assert not bad, f"LOCKED test matches found: {sorted(bad)[:3]}..."


def assert_no_canary(matches) -> None:
    bad = set(matches) & canary_matches()
    assert not bad, f"canary matches found in a tuning table: {sorted(bad)[:3]}..."
