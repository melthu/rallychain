"""Per-player adapters on a FROZEN shared next-shot model (goal 5).

The shared model gives logits L (log P) for each target stroke. An adapter adds a small, shrunk
per-player offset to L. Never trained on one player alone: every offset is a deviation from the
shared model, pulled toward zero by an L2 penalty (equivalently n/(n+tau) shrinkage for a
Gaussian prior), and the penalty is chosen by leave-one-match-out on training matches only.

Adapters (all convex in their per-player parameters):
  bias      b_p                      one 18-vector per player (hitter).
  ctx       b_p + c_{p,g}            plus an offset per (player, previous-shot type g), shrunk
                                     toward b_p (two penalties).
  opp       b_p + o_q                hitter offset + opponent offset q (what q forces).
  factor    b_p + B_g z_p            Maia4All-style: one r-vector z_p per player; shared
                                     context maps B_g learned across players (alternating fits).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

K = 18


def nll_rows(L, y):
    return logsumexp(L, 1) - L[np.arange(len(y)), y]


def fit_bias(L, y, lam, w=None):
    """argmin_b sum_i w_i * NLL(L_i + b) + lam/2 |b|^2. Returns b (K,)."""
    if len(y) == 0:
        return np.zeros(K)
    w = np.ones(len(y)) if w is None else w
    Y = np.zeros((len(y), K)); Y[np.arange(len(y)), y] = 1

    def f(b):
        Z = L + b
        lse = logsumexp(Z, 1)
        P = np.exp(Z - lse[:, None])
        v = (w * (lse - Z[np.arange(len(y)), y])).sum() + 0.5 * lam * b @ b
        g = (w[:, None] * (P - Y)).sum(0) + lam * b
        return v, g
    return minimize(f, np.zeros(K), jac=True, method="L-BFGS-B").x


def fit_grouped(L, y, groups, lam):
    """One bias per group (dict group -> b). Groups with no rows get zero."""
    return {g: fit_bias(L[groups == g], y[groups == g], lam) for g in np.unique(groups)}


def apply_grouped(B, groups):
    out = np.zeros((len(groups), K))
    for g, b in B.items():
        out[groups == g] = b
    return out


# ---------- adapter objects: fit(train) -> offsets(test) ----------

class Bias:
    """b_p per key (hitter or opponent)."""
    def __init__(self, lam, key="hitter"):
        self.lam, self.key = lam, key

    def fit(self, L, y, meta):
        self.B = fit_grouped(L, y, meta[self.key], self.lam)
        return self

    def offset(self, meta):
        return apply_grouped(self.B, meta[self.key])


class Ctx:
    """b_p + c_{p,g}: c shrunk toward 0 (i.e. toward the player's b_p) with its own penalty."""
    def __init__(self, lam, lam_ctx, ctx="prev"):
        self.lam, self.lam_ctx, self.ctx = lam, lam_ctx, ctx

    def fit(self, L, y, meta):
        self.b = Bias(self.lam).fit(L, y, meta)
        L2 = L + self.b.offset(meta)
        key = np.char.add(np.char.add(meta["hitter"].astype(str), "|"), meta[self.ctx].astype(str))
        self.C = fit_grouped(L2, y, key, self.lam_ctx)
        return self

    def offset(self, meta):
        key = np.char.add(np.char.add(meta["hitter"].astype(str), "|"), meta[self.ctx].astype(str))
        return self.b.offset(meta) + apply_grouped(self.C, key)


class Opp:
    """Hitter offset + opponent offset (alternating, 3 rounds)."""
    def __init__(self, lam, lam_opp):
        self.lam, self.lam_opp = lam, lam_opp

    def fit(self, L, y, meta):
        self.h = Bias(self.lam, "hitter"); self.o = Bias(self.lam_opp, "opponent")
        self.o.B = {}
        for _ in range(3):
            self.h.fit(L + self.o.offset(meta), y, meta)
            self.o.fit(L + self.h.offset(meta), y, meta)
        return self

    def offset(self, meta):
        return self.h.offset(meta) + self.o.offset(meta)


class Factor:
    """Maia4All-style low-rank context adapter: offset = b_p + B[g] @ z_p.
    B (G, K, r) shared, learned on all training players; z_p (r,) per player, L2 lam_z.
    Fit by alternating Adam-free L-BFGS on z (per player) and on B (jointly)."""
    def __init__(self, lam, lam_z, r=4, lam_B=10.0, ctx="prev", rounds=4, seed=0):
        self.lam, self.lam_z, self.r, self.lam_B, self.ctx, self.rounds, self.seed = lam, lam_z, r, lam_B, ctx, rounds, seed

    def _off(self, meta, Z):
        g = meta[self.ctx]
        out = np.zeros((len(g), K))
        for p, z in Z.items():
            m = meta["hitter"] == p
            if m.any():
                out[m] = np.einsum("nkr,r->nk", self.B[g[m]], z)
        return out

    def fit(self, L, y, meta):
        rng = np.random.default_rng(self.seed)
        G = int(meta[self.ctx].max()) + 1
        self.b = Bias(self.lam).fit(L, y, meta)
        L0 = L + self.b.offset(meta)
        players = np.unique(meta["hitter"])
        self.B = rng.normal(0, 0.05, (G, K, self.r))
        Z = {p: rng.normal(0, 0.1, self.r) for p in players}
        Y = np.zeros((len(y), K)); Y[np.arange(len(y)), y] = 1
        g = meta[self.ctx]
        for _ in range(self.rounds):
            # z step, per player
            for p in players:
                m = meta["hitter"] == p
                Bm, Lm, Ym = self.B[g[m]], L0[m], Y[m]

                def fz(z):
                    Zl = Lm + np.einsum("nkr,r->nk", Bm, z)
                    lse = logsumexp(Zl, 1); P = np.exp(Zl - lse[:, None])
                    v = (lse - (Zl * Ym).sum(1)).sum() + 0.5 * self.lam_z * z @ z
                    return v, np.einsum("nk,nkr->r", P - Ym, Bm) + self.lam_z * z
                Z[p] = minimize(fz, Z[p], jac=True, method="L-BFGS-B").x
            # B step, all players jointly
            Zr = np.stack([Z[p] for p in meta["hitter"]])  # (N, r)

            def fB(bf):
                B = bf.reshape(G, K, self.r)
                Zl = L0 + np.einsum("nkr,nr->nk", B[g], Zr)
                lse = logsumexp(Zl, 1); P = np.exp(Zl - lse[:, None])
                v = (lse - (Zl * Y).sum(1)).sum() + 0.5 * self.lam_B * (bf @ bf)
                Gr = np.zeros_like(B)
                np.add.at(Gr, g, np.einsum("nk,nr->nkr", P - Y, Zr))
                return v, Gr.ravel() + self.lam_B * bf
            self.B = minimize(fB, self.B.ravel(), jac=True, method="L-BFGS-B",
                              options={"maxiter": 200}).x.reshape(G, K, self.r)
        self.Z = Z
        return self

    def fit_players_only(self, L, y, meta):
        """Refit b_p and z_p with B frozen (for the gain-vs-matches curve)."""
        self.b = Bias(self.lam).fit(L, y, meta)
        L0 = L + self.b.offset(meta)
        Y = np.zeros((len(y), K)); Y[np.arange(len(y)), y] = 1
        g = meta[self.ctx]
        for p in np.unique(meta["hitter"]):
            m = meta["hitter"] == p
            Bm, Lm, Ym = self.B[g[m]], L0[m], Y[m]

            def fz(z):
                Zl = Lm + np.einsum("nkr,r->nk", Bm, z)
                lse = logsumexp(Zl, 1); P = np.exp(Zl - lse[:, None])
                return ((lse - (Zl * Ym).sum(1)).sum() + 0.5 * self.lam_z * z @ z,
                        np.einsum("nk,nkr->r", P - Ym, Bm) + self.lam_z * z)
            self.Z[p] = minimize(fz, np.zeros(self.r), jac=True, method="L-BFGS-B").x
        return self

    def offset(self, meta):
        return self.b.offset(meta) + self._off(meta, self.Z)


def newton_bias(L, y, lam, b0=None, w=None, B=None, iters=4):
    """Fast fit of argmin_z sum w NLL(L + z B^T) + lam/2 |z|^2 by Newton steps from b0.
    B (K, r) maps an r-vector to logits; B=None means the full 18-vector (B = I)."""
    n = len(y)
    r = K if B is None else B.shape[1]
    z = np.zeros(r) if b0 is None else b0.copy()
    if n == 0:
        return z
    w = np.ones(n) if w is None else w
    for _ in range(iters):
        Z = L + (z if B is None else B @ z)
        Z = Z - Z.max(1, keepdims=True)
        P = np.exp(Z); P /= P.sum(1, keepdims=True)
        G = (w[:, None] * P).sum(0); G[...] -= np.bincount(y, w, K)  # sum w (P - Y)
        H = np.diag((w[:, None] * P).sum(0)) - (w[:, None] * P).T @ P
        if B is not None:
            G, H = B.T @ G, B.T @ H @ B
        step = np.linalg.solve(H + lam * np.eye(r), G + lam * z)
        z = z - step
        if np.abs(step).max() < 1e-4:
            break
    return z
