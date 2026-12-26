"""The whole rally so far as the same three tokens at every moment (after Birdseye's student: attention along each token's
own track, then between the tokens of one moment, alternating), looking back only, with several output heads.

Tokens at a step: me, opponent, shuttle, in the frame of the player whose next shot is asked for. Each rally is read
twice, once from either side. Time attention is causal and reaches `memory` steps back, so every step is a forecast made
with what had been seen by then. Heads (each optional): call = shot type, direction given the type; flight = launch
elevation, speed and direction in bins given the type; motion = where feet and shuttle are next and where the whole
flight later puts the shuttle now (training only); hit = chance that the next hit comes in each 0.1 s from now, by whom, or that
the rally is over; outcome = how the shot in the air ends (stays in play, wins the rally, out, net).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as Fn


HIT_BINS = 21                            # 0.1 s each, the last one = 2 s or more


def rotate(q, pos):                      # rotary time code on (B, heads, T, dim)
    f = 10000 ** (-torch.arange(0, q.shape[-1], 2) / q.shape[-1]); a = pos[:, None] * f; c, s = a.cos(), a.sin()
    x, y = q[..., ::2], q[..., 1::2]; return torch.stack([x * c - y * s, x * s + y * c], -1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, d, heads, drop):
        super().__init__()
        self.h, self.p = heads, drop; self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)

    def forward(self, z, mask=None, pos=None):
        B, T, d = z.shape; q, k, v = self.qkv(z).reshape(B, T, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        if pos is not None:
            q, k = rotate(q, pos), rotate(k, pos)
        w = Fn.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.p if self.training else 0.0)
        return self.out(w.transpose(1, 2).reshape(B, T, d))


class Block(nn.Module):
    def __init__(self, d, heads, drop):
        super().__init__()
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d); self.drop = nn.Dropout(drop)
        self.track, self.frame = Attention(d, heads, drop), Attention(d, heads, drop)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d))

    def forward(self, z, mask, pos):                          # (B, T, K, d)
        B, T, K, d = z.shape
        z = z + self.drop(self.track(self.n1(z).transpose(1, 2).reshape(B * K, T, d), mask, pos)).reshape(B, K, T, d).transpose(1, 2)
        z = z + self.drop(self.frame(self.n2(z).reshape(B * T, K, d))).reshape(B, T, K, d)
        return z + self.drop(self.ff(self.n3(z)))


class RallyNet(nn.Module):
    def __init__(self, sizes, n_motion, d=64, blocks=2, heads=4, drop=0.2, memory=0, bins=24, n_types=18):
        super().__init__()
        self.memory = memory; self.inp = nn.ModuleList([nn.Sequential(nn.Linear(s, d), nn.GELU(), nn.Linear(d, d)) for s in sizes])
        self.kind = nn.Parameter(torch.randn(len(sizes), d) * 0.02); self.blocks = nn.ModuleList([Block(d, heads, drop) for _ in range(blocks)])
        self.norm = nn.LayerNorm(d); D = 2 * d; self.mix = nn.Sequential(nn.Linear(len(sizes) * d + 4, D), nn.GELU(), nn.Dropout(drop))
        self.now = nn.Sequential(nn.Linear(sum(sizes) + 4, 3 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(3 * d, D))   # straight path from the moment's own tokens
        self.out_type = nn.Linear(D, n_types); self.te = nn.Embedding(n_types, D)
        head = lambda n: nn.Sequential(nn.Linear(D, d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, n))  # noqa: E731
        self.out_dir, self.out_flight, self.out_motion, self.out_hit = head(3), head(3 * bins), head(n_motion), head(2 * HIT_BINS + 1); self.out_end = head(4)

    def forward(self, tok, lead=None):
        """tok: list of (B, T, size), padded at the end. lead (B, T): seconds until the hit asked about, NaN = not told.
        It only reaches the read-out of its own step, never the attention."""
        return self.read(self.look(tok), torch.cat(tok, -1), torch.full(tok[0].shape[:2], torch.nan) if lead is None else lead)

    def look(self, tok):
        T = tok[0].shape[1]; i = torch.arange(T); ago = i[:, None] - i; mask = (ago >= 0) & ((ago < self.memory) if self.memory else True)
        z = torch.stack([f(t) for f, t in zip(self.inp, tok)], 2) + self.kind
        for b in self.blocks:
            z = b(z, mask, i.float())
        return self.norm(z).flatten(2)

    def read(self, z, raw, lead):
        on = torch.isfinite(lead); u = torch.nan_to_num(lead); lead = torch.stack([on.float(), u * on, torch.exp(-u / 0.1) * on, torch.exp(-u / 0.3) * on], -1)
        return self.mix(torch.cat([z, lead], -1)) + self.now(torch.cat([raw, lead], -1))              # (..., 2d)
