from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score


def evaluate(P: np.ndarray, y: np.ndarray, groups: np.ndarray | None = None, n_boot: int = 1000, seed: int = 0) -> dict:
    """P: (N, C) predicted probabilities, rows sum to 1. y: (N,) int labels."""
    P = np.clip(P, 1e-12, 1)
    P = P / P.sum(1, keepdims=True)
    order = np.argsort(-P, 1)
    hit1 = order[:, 0] == y
    hit3 = (order[:, :3] == y[:, None]).any(1)
    nll = -np.log(P[np.arange(len(y)), y])
    out = {
        "n": int(len(y)),
        "top1": float(hit1.mean()),
        "top3": float(hit3.mean()),
        "nll": float(nll.mean()),
        "ece": ece(P, y),
        "macro_f1": float(f1_score(y, order[:, 0], average="macro", labels=np.arange(P.shape[1]))),
    }
    if groups is not None:  # match-level bootstrap CI on top-1
        rng = np.random.default_rng(seed)
        ug, inv = np.unique(groups, return_inverse=True)
        s = np.bincount(inv, hit1.astype(float)); c = np.bincount(inv)
        bs = [(s[i].sum() / c[i].sum()) for i in (rng.integers(0, len(ug), len(ug)) for _ in range(n_boot))]
        out["top1_ci95"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    return out


def ece(P: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    conf = P.max(1); pred = P.argmax(1); acc = pred == y
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def reliability(P: np.ndarray, y: np.ndarray, n_bins: int = 10):
    conf = P.max(1); acc = P.argmax(1) == y
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = bins == b
        if m.sum() >= 20:
            rows.append((conf[m].mean(), acc[m].mean(), int(m.sum())))
    return np.array(rows)
