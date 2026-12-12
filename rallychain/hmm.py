"""Discrete-emission HMM over shot types, trained with batched (vectorised) Baum-Welch.

Hidden states are learned 'rally situations'. The next shot is predicted by forward filtering
on strokes 1..t, one transition step, then the emission distribution renormalised over the 18
real types ('unknown' is an input symbol only)."""
from __future__ import annotations

import numpy as np

from .data import N_TYPES

V = N_TYPES + 1  # + unknown


def _pad(seqs):
    T = max(len(s) for s in seqs)
    O = np.zeros((len(seqs), T), int); M = np.zeros((len(seqs), T), bool)
    for i, s in enumerate(seqs):
        O[i, :len(s)] = s; M[i, :len(s)] = True
    return O, M


class HMM:
    def __init__(self, n_states=16, n_iter=150, n_init=3, tol=1e-4, prior=1e-2, seed=0):
        self.k, self.n_iter, self.n_init, self.tol, self.prior, self.seed = n_states, n_iter, n_init, tol, prior, seed

    def _forward(self, O, M, pi, A, B):
        N, T = O.shape
        al = np.zeros((N, T, self.k)); c = np.ones((N, T))
        a = pi[None] * B[:, O[:, 0]].T
        c[:, 0] = a.sum(1); al[:, 0] = a / c[:, :1]
        for t in range(1, T):
            a = (al[:, t - 1] @ A) * B[:, O[:, t]].T
            s = a.sum(1); m = M[:, t]
            c[m, t] = s[m]
            al[:, t] = np.where(m[:, None], a / np.where(m, s, 1)[:, None], al[:, t - 1])
        return al, c

    def _em(self, O, M, rng):
        k = self.k
        pi = rng.dirichlet(np.ones(k))
        A = rng.dirichlet(np.ones(k) * 2, size=k)
        marg = np.bincount(O[M], minlength=V) + 1.0; marg /= marg.sum()
        B = rng.dirichlet(marg * 50, size=k)
        prev = -np.inf
        N, T = O.shape
        for it in range(self.n_iter):
            al, c = self._forward(O, M, pi, A, B)
            ll = np.log(c[M]).sum()
            be = np.ones((N, T, k))
            BO = np.transpose(B[:, O], (1, 2, 0))  # (N, T, k) emission prob of observed symbol
            for t in range(T - 2, -1, -1):
                m = M[:, t + 1]
                b = (BO[:, t + 1] * be[:, t + 1]) @ A.T / c[:, t + 1:t + 2]
                be[:, t] = np.where(m[:, None], b, 1.0)
            g = al * be; g /= g.sum(2, keepdims=True); g *= M[..., None]
            mt = M[:, 1:, None]
            Xi = np.einsum("nti,ntj->ij", al[:, :-1] * mt, BO[:, 1:] * be[:, 1:] / c[:, 1:, None] * mt)
            A = A * Xi + self.prior; A /= A.sum(1, keepdims=True)
            Bn = np.zeros((k, V))
            for v in range(V):
                Bn[:, v] = g[O == v].sum(0)
            B = Bn + self.prior; B /= B.sum(1, keepdims=True)
            pi = g[:, 0].sum(0) + self.prior; pi /= pi.sum()
            if ll - prev < self.tol * abs(ll):
                break
            prev = ll
        return ll, pi, A, B

    def fit(self, seqs):
        O, M = _pad(seqs)
        best = None
        for i in range(self.n_init):
            r = self._em(O, M, np.random.default_rng(self.seed + i))
            if best is None or r[0] > best[0]:
                best = r
        self.loglik, self.pi, self.A, self.B = best
        return self

    def predict_seq(self, s):
        """(len(s)-1, 18): P(y_i | y_1..y_{i-1}) for i = 2..n."""
        a = self.pi * self.B[:, s[0]]; a /= a.sum()
        out = []
        for i in range(1, len(s)):
            ps = a @ self.A
            p = ps @ self.B[:, :N_TYPES]; out.append(p / p.sum())
            a = ps * self.B[:, s[i]]; a /= a.sum()
        return np.array(out).reshape(-1, N_TYPES)
