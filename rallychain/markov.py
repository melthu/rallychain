"""Markov-chain baselines over shot types (18 targets + 'unknown' input token).
Order 1: P(y_{t+1} | y_t) with add-alpha smoothing.
Order 2: P(y_{t+1} | y_{t-1}, y_t), Dirichlet-backed-off to order 1 (strength beta)."""
from __future__ import annotations

import numpy as np

from .data import N_TYPES

V = N_TYPES + 2  # + unknown + START


class Markov:
    def __init__(self, order: int = 1, alpha: float = 1.0, beta: float = 5.0):
        self.order, self.alpha, self.beta = order, alpha, beta

    def fit(self, seqs):
        S = V - 1
        c1 = np.zeros((V, N_TYPES)); c2 = np.zeros((V, V, N_TYPES))
        for s in seqs:
            s = np.concatenate([[S], s])
            for i in range(2, len(s)):  # predict s[i] (stroke >= 2)
                if s[i] >= N_TYPES:
                    continue
                c1[s[i - 1], s[i]] += 1
                c2[s[i - 2], s[i - 1], s[i]] += 1
        self.p1 = (c1 + self.alpha) / (c1 + self.alpha).sum(1, keepdims=True)
        n2 = c2.sum(2, keepdims=True)
        self.p2 = (c2 + self.beta * self.p1[None]) / (n2 + self.beta)
        return self

    def predict_seq(self, s):
        """Return (len(s)-1, 18) predictions for strokes 2..n given the prefix."""
        S = V - 1
        s = np.concatenate([[S], s])
        out = []
        for i in range(2, len(s)):
            out.append(self.p1[s[i - 1]] if self.order == 1 else self.p2[s[i - 2], s[i - 1]])
        return np.array(out).reshape(-1, N_TYPES)
