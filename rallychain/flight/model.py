"""Next flight from the 3D rally so far: a small causal transformer with a mixture-of-Gaussians output, and the
separate naming model that turns a flight into a ShuttleSet shot type.

Tokens of a rally: state 1, flight 1, state 2, flight 2, ... The output at state k is a mixture over the 6 numbers of
flight k. Shot names never enter the flight model. Flights the video could not fit (lost shuttle, mostly the last shot
of a rally) are not flight targets; a small head on the detached rally vector gives P(flight unreadable) and the shot
types of such strokes, used only when the forecast is turned into shot names.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

N_TYPES = 18
NU = 6.0         # Student-t degrees of freedom
SIG_MIN = 0.05   # floor of the diagonal of the Cholesky factor, in standard deviations of the training flights


class Norm:
    """Standardise with training rows, clip to +-6 sd, NaN -> 0 plus a missing flag."""

    def __init__(self, A):
        self.m, self.s = np.nanmedian(A, 0), np.maximum(np.nanstd(np.clip(A, *np.nanpercentile(A, [0.5, 99.5], 0)), 0), 1e-3)

    def z(self, A):
        return (A - self.m) / self.s

    def __call__(self, A):
        Z = self.z(A)
        return np.concatenate([np.nan_to_num(np.clip(Z, -6, 6)), np.isnan(Z)], -1).astype(np.float32)


class FlightNet(nn.Module):
    def __init__(self, n_state, n_flight, k=8, d=96, layers=3, heads=4, drop=0.1, max_hits=80, early=False, type_first=False, move=0, direct=False, bins=0, sig_min=SIG_MIN):
        super().__init__()
        self.early, self.type_first = early, type_first
        if type_first:   # P(type) x P(flight | type)
            self.te = nn.Embedding(N_TYPES, d)
        self.bins, self.sig_min = bins, sig_min
        self.k, self.direct, self.move = k, direct, move
        self.fs = nn.Sequential(nn.Linear(n_state, d), nn.GELU(), nn.Linear(d, d))
        self.ff = nn.Sequential(nn.Linear(n_flight, d), nn.GELU(), nn.Linear(d, d))
        if move:
            self.fm = nn.Sequential(nn.Linear(move, d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, d))
        self.kind, self.pos = nn.Embedding(2, d), nn.Embedding(max_hits, d)
        lay = nn.TransformerEncoderLayer(d, heads, 2 * d, drop, "gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(lay, layers, enable_nested_tensor=False)
        self.norm, self.drop = nn.LayerNorm(d), nn.Dropout(drop)
        # P(flight) = P(contact point) x P(launch | contact point), each a mixture over 3 numbers
        self.contact = nn.Linear(d, 4 * 10)
        self.fc = nn.Sequential(nn.Linear(3, d), nn.GELU(), nn.Linear(d, d))
        self.launch = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, k * 10))
        if bins:
            self.bh = nn.ModuleList([nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, bins)) for _ in range(3)])
            self.be = nn.ModuleList([nn.Embedding(bins, d) for _ in range(3)])
            self.register_buffer("edges", torch.zeros(3, bins + 1))
        self.lost = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1 + N_TYPES))
        self.out_type = nn.Linear(d, N_TYPES)
        self.probe = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, N_TYPES))
        self.dir_type = nn.Embedding(N_TYPES, d)   # P(direction | shot type), rallychain/calls.py
        self.out_dir = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, 3))
        self.register_buffer("tril", torch.tril_indices(3, 3))
        self.means = nn.Parameter(torch.randn(k, 3))

    def direction(self, h, y):
        return self.out_dir(h + self.dir_type(y))

    def encode(self, S, F, M=None):
        B, T, _ = S.shape
        p = self.pos(torch.arange(T, device=S.device).clamp(max=self.pos.num_embeddings - 1))
        s = self.fs(S) + self.kind.weight[0] + p
        if self.move:
            s = s + self.fm(M)
        h = torch.stack([s, self.ff(F) + self.kind.weight[1] + p], 2).reshape(B, 2 * T, -1)
        mask = torch.triu(torch.ones(2 * T, 2 * T, dtype=torch.bool), 1)
        if self.early:   # forecasting before the hit: state k must not see flight k-1, which is still in the air
            i = torch.arange(1, T); mask[2 * i, 2 * i - 1] = True
        return self.drop(self.norm(self.enc(h, mask=mask))[:, 0::2])

    def _mix(self, o, shift):
        o = o.reshape(o.shape[:-1] + (-1, 10))
        L = torch.zeros(o.shape[:-1] + (3, 3), dtype=o.dtype)
        L[..., self.tril[0], self.tril[1]] = o[..., 4:]
        dg = torch.diagonal(L, dim1=-2, dim2=-1)
        return o[..., 0].log_softmax(-1), o[..., 1:4] + shift, L - torch.diag_embed(dg) + torch.diag_embed(Fn.softplus(dg) + self.sig_min)

    def contact_mix(self, h, anchor):
        """anchor (N,3): where the incoming flight ended (standardised u, d, z; 0 if unknown); contact = a shift from it."""
        return self._mix(self.contact(h), anchor[:, None])

    def set_bins(self, Y):
        """Equal-count bin edges of the 3 launch numbers from training flights (N,3), standardised units."""
        qs = torch.linspace(0, 1, self.bins + 1); self.edges = torch.stack([torch.quantile(Y[:, j], qs) for j in range(3)])
        for j in range(3):   # keep edges increasing where many flights share one value
            self.edges[j] = torch.cummax(self.edges[j] + torch.arange(self.bins + 1) * 1e-5, 0).values

    ORDER = (1, 0, 2)   # elevation, then speed given it, then direction given both

    def _bin(self, y):
        return torch.stack([(torch.bucketize(y[:, j].contiguous(), self.edges[j, 1:-1].contiguous())) for j in range(3)], 1)

    def bins_logp(self, h, c, y):
        z = h + self.fc(c); b = self._bin(y); lp = 0
        for i, j in enumerate(self.ORDER):
            o = self.bh[i](z).log_softmax(-1); w = self.edges[j, 1:] - self.edges[j, :-1]
            lp = lp + (o - w.log()).gather(1, b[:, j:j + 1])[:, 0]; z = z + self.be[i](b[:, j])
        return lp

    def bins_draw(self, h, c, gen):
        z = h + self.fc(c); out = [None] * 3
        for i, j in enumerate(self.ORDER):
            b = torch.multinomial(self.bh[i](z).softmax(-1), 1, generator=gen)[:, 0]
            lo, hi = self.edges[j][b], self.edges[j][b + 1]; out[j] = lo + (hi - lo) * torch.rand(len(b), generator=gen)
            z = z + self.be[i](b)
        return torch.stack(out, 1)

    def launch_mix(self, h, c):
        return self._mix(self.launch(h + self.fc(c)), self.means)

    def logp(self, h, anchor, y):
        """log density of the contact point and of the launch given it (standardised units)."""
        lc = self._logp(self.contact_mix(h, anchor), y[:, :3])
        if self.bins:
            return lc, self.bins_logp(h, y[:, :3], y[:, 3:])
        return lc, self._logp(self.launch_mix(h, y[:, :3]), y[:, 3:])

    @staticmethod
    def _logp(mix, y):
        w, mu, L = mix
        e = torch.linalg.solve_triangular(L, (y[:, None] - mu)[..., None], upper=False)[..., 0]
        # Student-t per component: noisy 3D fits have heavy tails
        c = math.lgamma((NU + 3) / 2) - math.lgamma(NU / 2) - 1.5 * math.log(NU * math.pi)
        lp = c - torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1) - (NU + 3) / 2 * torch.log1p((e ** 2).sum(-1) / NU)
        return torch.logsumexp(w + lp, -1)

    @staticmethod
    def _draw(mix, n, gen, rng):
        w, mu, L = mix; N = len(w); c = torch.multinomial(w.exp(), n, True, generator=gen); r = torch.arange(N)[:, None]
        chi = torch.from_numpy(rng.chisquare(NU, (N, n)).astype(np.float32)) / NU
        e = torch.randn(N, n, 3, generator=gen) / chi.sqrt()[..., None]
        return mu[r, c] + (L[r, c] @ e[..., None])[..., 0]

    def given(self, h, y):
        """Rally vector told the shot type (type-first models)."""
        return h + self.te(y) if self.type_first else h

    def sample(self, h, anchor, n, seed):
        """(N, n, 6) sampled flights, standardised units. Type-first models draw a type per flight first."""
        if self.type_first:
            t = torch.multinomial(self.out_type(h).softmax(-1), n, True, generator=torch.Generator().manual_seed(seed))
            return torch.cat([self._sample(self.given(h[i:i + 500].repeat_interleave(n, 0), t[i:i + 500].reshape(-1)),
                                           anchor[i:i + 500].repeat_interleave(n, 0), 1, seed + i).reshape(-1, n, 6) for i in range(0, len(h), 500)])
        return self._sample(h, anchor, n, seed)

    def _sample(self, h, anchor, n, seed):
        gen, rng = torch.Generator().manual_seed(seed), np.random.default_rng(seed); out = []
        for i in range(0, len(h), 500):
            hb = h[i:i + 500]; c = self._draw(self.contact_mix(hb, anchor[i:i + 500]), n, gen, rng).reshape(-1, 3)
            hr = hb.repeat_interleave(n, 0)
            l = self.bins_draw(hr, c, gen) if self.bins else self._draw(self.launch_mix(hr, c), 1, gen, rng)[:, 0]
            out.append(torch.cat([c, l], 1).reshape(len(hb), n, 6))
        return torch.cat(out)


class Namer(nn.Module):
    """(flight, situation at the hit) -> shot type, and where the label puts the landing (sideways, depth)."""

    def __init__(self, n_in, d=128, drop=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, d), nn.GELU(), nn.Dropout(drop))
        self.out_type, self.land = nn.Linear(d, N_TYPES), nn.Linear(d, 2)

    def forward(self, x):
        h = self.net(x)
        return self.out_type(h), self.land(h)
