"""Point landing prediction from a next-shot distribution (G1 landing gate, scored end to end).

The model gives P(type) (N,18) and, per type, a k-Gaussian mixture over the landing point in the
hitter's normalised frame (u, v) (see rallychain/nn). The gate scores ONE point per stroke by its
distance to the true landing (median, metres), so the point should minimise expected distance:
the spatial (geometric) median of the full mixture, not its mean (the mean of a net-or-clear
mixture lands mid-court, where nothing goes).

P(type) and the per-type mixtures may come from different models (e.g. the G1 stack for P(type),
the transformer for the landing head).
"""
from __future__ import annotations

import numpy as np

from .nn.seq import SX, SY

UNIT_M = 0.02  # 1 court unit ~ 2 cm


def _metric(uv):
    return np.stack([uv[..., 0] * SX, uv[..., 1] * SY], -1) * UNIT_M  # normalised -> metres


def err_m(pred_uv, true_uv):
    d = _metric(pred_uv) - _metric(true_uv)
    return np.sqrt((d ** 2).sum(-1))


def mixture_mean(P, mix):
    w = np.exp(mix[..., 0])                       # (N,18,k)
    mu_t = (w[..., None] * mix[..., 1:3]).sum(-2)  # (N,18,2)
    return (P[..., None] * mu_t).sum(1)


def sample(P, mix, S=256, rng=None):
    """S samples per row from sum_t P_t sum_c w_tc N(mu_tc, sig_tc). Returns (N,S,2)."""
    rng = rng or np.random.default_rng(0)
    N, T, K, _ = mix.shape
    joint = (P[..., None] * np.exp(mix[..., 0])).reshape(N, T * K)
    joint /= joint.sum(1, keepdims=True)
    cdf = np.cumsum(joint, 1)
    u = rng.random((N, S))
    comp = np.minimum((cdf[:, None, :] < u[..., None]).sum(-1), T * K - 1)  # (N,S)
    flat = mix.reshape(N, T * K, 5)
    sel = np.take_along_axis(flat, comp[..., None], 1)  # (N,S,5)
    return sel[..., 1:3] + sel[..., 3:5] * rng.standard_normal((N, S, 2))


def geometric_median(P, mix, S=256, iters=30, rng=None):
    """Weiszfeld on S mixture samples, in metres, started at the mixture mean."""
    X = _metric(sample(P, mix, S, rng))           # (N,S,2) metres
    z = _metric(mixture_mean(P, mix))             # (N,2)
    for _ in range(iters):
        d = np.sqrt(((X - z[:, None]) ** 2).sum(-1)).clip(1e-4)
        w = 1 / d
        z = (w[..., None] * X).sum(1) / w.sum(1, keepdims=True)
    return np.stack([z[:, 0] / UNIT_M / SX, z[:, 1] / UNIT_M / SY], -1)  # back to normalised


def top_type_mode(P, mix):
    """Mean of the most likely type's mixture (a 'commit to one shot' baseline)."""
    t = P.argmax(1)
    m = mix[np.arange(len(t)), t]
    w = np.exp(m[..., 0])
    return (w[..., None] * m[..., 1:3]).sum(-2)


def max_coverage(P, mix, r_m=1.40, S=512, n_cand=64, rng=None):
    """The point that maximises the model's probability of landing within r_m of it (the gate
    is 'median error <= r', i.e. at least half the strokes within r). Candidates = the component
    means plus a subset of samples; coverage estimated on S samples."""
    rng = rng or np.random.default_rng(1)
    N, T, K, _ = mix.shape
    X = sample(P, mix, S, rng)                                    # (N,S,2) normalised
    cand = np.concatenate([mix[..., 1:3].reshape(N, T * K, 2), X[:, :n_cand]], 1)  # (N,C,2)
    Xm, Cm = _metric(X), _metric(cand)
    best = np.zeros((N, 2)); bestc = np.full(N, -1.0)
    for j in range(Cm.shape[1]):
        d2 = ((Xm - Cm[:, j:j + 1]) ** 2).sum(-1)
        cov = (d2 <= r_m ** 2).mean(1)
        upd = cov > bestc
        bestc[upd] = cov[upd]; best[upd] = cand[upd, j]
    return best, bestc
