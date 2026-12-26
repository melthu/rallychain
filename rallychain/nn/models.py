"""Neural next-shot models (architectures A, B, C from the Dec 12 proposal).

Shared parts
  StrokeEmbed   per-field embeddings of a stroke's full fields (+ known flags), summed.
  ContactEmbed  the target's contact fields (positions, hit height) + context.
  ContractHead  P(type) over 18 types, then p(landing | type) as a 3-Gaussian mixture per type,
                sigma floor 15 court units (30 cm).

A   causal transformer (or GRU) over tokens [full(j-1) + contact(j) + ctx(j)].
C   modules on A: player FiLM (with unknown-player dropout), match memory (cross-attention to
    summaries of earlier rallies in the match), pressure flags (always in ctx; ablated by zeroing).
B   stroke autoencoder: encoder E(full fields) -> z (32-d), optional VQ codebook (B2); the
    transformer runs over z of past strokes and predicts z_hat; the shared decoder D scores the
    18 types and the landing from z_hat ("decode and score").
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data import N_TYPES
from .seq import CON_CAT_SIZES, FULL_CAT_SIZES, SX, SY

LOG2PI = math.log(2 * math.pi)
SIG_FLOOR = torch.tensor([15 / SX, 15 / SY])  # 15 court units in normalised coords
LOG_JAC = math.log(SX * SY)  # normalised -> court units (density per unit^2)


class StrokeEmbed(nn.Module):
    """Sum of per-field embeddings for a stroke's full fields, with field masking."""

    def __init__(self, d, p_mask=0.0):
        super().__init__()
        self.cats = nn.ModuleList(nn.Embedding(n + 1, d) for n in FULL_CAT_SIZES)  # +1 = masked
        self.num = nn.Linear(8 + 4, d)
        self.p_mask = p_mask
        self.norm = nn.LayerNorm(d)

    def forward(self, cat, num, known):
        if self.training and self.p_mask > 0:
            m = torch.rand(cat.shape, device=cat.device) < self.p_mask
            sizes = torch.tensor(FULL_CAT_SIZES, device=cat.device)
            cat = torch.where(m, sizes.expand_as(cat), cat)
            pm = torch.rand(known.shape, device=cat.device) < self.p_mask
            known = known * (~pm)
            num = num * known.repeat_interleave(2, -1)
        e = sum(emb(cat[..., i]) for i, emb in enumerate(self.cats))
        return self.norm(e + self.num(torch.cat([num, known], -1)))


class ContactEmbed(nn.Module):
    def __init__(self, d, n_ctx=9):
        super().__init__()
        self.cats = nn.ModuleList(nn.Embedding(n, d) for n in CON_CAT_SIZES)
        self.num = nn.Linear(4 + 2 + n_ctx, d)
        self.norm = nn.LayerNorm(d)

    def forward(self, cat, num, known, ctx):
        e = sum(emb(cat[..., i]) for i, emb in enumerate(self.cats))
        return self.norm(e + self.num(torch.cat([num, known, ctx], -1)))


class ContractHead(nn.Module):
    """type logits from h; landing mixture from [h, type embedding]."""

    def __init__(self, d_in, d=96, k=3):
        super().__init__()
        self.type_mlp = nn.Sequential(nn.Linear(d_in, d), nn.GELU(), nn.Linear(d, N_TYPES))
        self.temb = nn.Embedding(N_TYPES, d)
        self.land = nn.Sequential(nn.Linear(d_in + d, d), nn.GELU(), nn.Linear(d, k * 5))
        self.k = k

    def type_logits(self, h):
        return self.type_mlp(h)

    def mixture(self, h, t):
        """h (..., d_in), t (...,) type ids -> (logw, mu, sig) each (..., k[, 2])."""
        o = self.land(torch.cat([h, self.temb(t)], -1)).unflatten(-1, (self.k, 5))
        logw = F.log_softmax(o[..., 0], -1)
        mu = o[..., 1:3]
        sig = F.softplus(o[..., 3:5]) + SIG_FLOOR.to(h.device)
        return logw, mu, sig

    def land_nll(self, h, t, xy):
        """-log p(xy | type) in court units (per unit^2)."""
        logw, mu, sig = self.mixture(h, t)
        z = (xy.unsqueeze(-2) - mu) / sig
        lp = -0.5 * (z ** 2).sum(-1) - torch.log(sig).sum(-1) - LOG2PI
        return -(torch.logsumexp(logw + lp, -1)) + LOG_JAC


def contract_loss(head, h, b, w_land=1.0, ls=0.0):
    y, m = b["y"], b["y"] >= 0
    logits = head.type_logits(h)
    ce = F.cross_entropy(logits[m], y[m], label_smoothing=ls)
    lm = b["land_known"]
    ln = head.land_nll(h[lm], y[lm], b["land"][lm]).mean() if lm.any() else ce * 0
    return ce + w_land * (ln - LOG_JAC) / 10, ce, ln  # landing scaled down to balance gradients


def causal_mask(T, device):
    return torch.triu(torch.ones(T, T, dtype=torch.bool, device=device), 1)


class Backbone(nn.Module):
    def __init__(self, d=96, layers=3, heads=4, drop=0.1, kind="transformer", max_len=128, window=None, loops=1):
        super().__init__()
        self.kind, self.window, self.loops = kind, window, loops  # loops > 1: same layers re-applied (looped transformer)
        if kind == "transformer":
            L = nn.TransformerEncoderLayer(d, heads, 4 * d, drop, batch_first=True, norm_first=True,
                                           activation="gelu")
            self.enc = nn.TransformerEncoder(L, layers, enable_nested_tensor=False)
            self.pos = nn.Embedding(max_len, d)
        elif kind == "gru":
            self.enc = nn.GRU(d, d, layers, batch_first=True, dropout=drop)
        self.out_norm = nn.LayerNorm(d)

    def forward(self, x, pad):
        T = x.shape[1]
        if self.kind == "transformer":
            x = x + self.pos(torch.arange(T, device=x.device).clamp(max=self.pos.num_embeddings - 1))
            m = causal_mask(T, x.device)
            if self.window is not None:  # history window: only the last `window` tokens visible
                i = torch.arange(T, device=x.device)
                m = m | (i[:, None] - i[None, :] >= self.window)
            h = x
            for _ in range(self.loops):
                h = self.enc(h, mask=m)  # pads sit after every real token, so causal masking covers them
        else:
            h, _ = self.enc(x)
        return self.out_norm(h)


class Memory(nn.Module):
    """Cross-attention from each token to summaries of EARLIER rallies of the same match.

    A rally summary is seen from the current hitter's side: [mean of that player's strokes,
    mean of the other player's strokes, did that player win the rally]. Strokes are embedded with
    the model's own StrokeEmbed (detached from nothing: trained end to end).
    """

    def __init__(self, d, heads=4, drop=0.1):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(2 * d + 3, d), nn.GELU(), nn.Linear(d, d))
        self.null = nn.Parameter(torch.zeros(1, 1, d))
        self.att = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.norm = nn.LayerNorm(d)
        self.age = nn.Linear(1, d)

    def forward(self, h, se, b):
        """h (B,T,d) backbone output; se (B,T,d) stroke embeddings of each rally's own strokes."""
        B, T, d = h.shape
        valid = (~b["pad"]).float().unsqueeze(-1)
        side = b["hitter_side"].float().unsqueeze(-1)  # 1 if stroke hit by match player P0
        s0 = (se * valid * side).sum(1) / (valid * side).sum(1).clamp(min=1)
        s1 = (se * valid * (1 - side)).sum(1) / (valid * (1 - side)).sum(1).clamp(min=1)
        w0 = b["winner_side"]  # (B,) 1 = P0 won, 0 = P1 won, -1 unknown
        won0 = torch.stack([(w0 == 1).float(), (w0 == 0).float(), (w0 < 0).float()], -1)
        won1 = torch.stack([(w0 == 0).float(), (w0 == 1).float(), (w0 < 0).float()], -1)
        m0 = self.proj(torch.cat([s0, s1, won0], -1))  # summary from P0's side
        m1 = self.proj(torch.cat([s1, s0, won1], -1))
        # keys: every rally in the batch; allowed if same match and earlier rally
        same = b["match_id"][:, None] == b["match_id"][None, :]
        earlier = b["rally_idx"][None, :] < b["rally_idx"][:, None]
        allow = same & earlier  # (B query rally, B key rally)
        age = (b["rally_idx"][:, None] - b["rally_idx"][None, :]).float().clamp(min=0)
        age_e = self.age(torch.log1p(age).unsqueeze(-1) / 5)  # (B,B,d)
        out = torch.zeros_like(h)
        for s, mem in ((1, m0), (0, m1)):
            # queries of tokens whose hitter is P0 use m0, else m1
            kv = mem.unsqueeze(0) + age_e  # (B, B, d)
            kv = torch.cat([self.null.expand(B, 1, d), kv], 1)
            am = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=h.device), ~allow], 1)
            o, _ = self.att(self.norm(h), kv, kv, key_padding_mask=am)
            sel = (b["hitter_side"] == s).float().unsqueeze(-1)
            out = out + o * sel
        return h + out


class NextShotNet(nn.Module):
    """Architectures A and C (modules toggled by flags)."""

    def __init__(self, d=96, layers=3, kind="transformer", n_players=0, memory=False, drop=0.1,
                 p_mask=0.1, p_unk=0.15, window=None, contact=True, pressure=True, w_land=1.0, ls=0.0, n_ctx=9, extra_skip=False, loops=1, w_dir=0.0):
        super().__init__()
        # w_dir > 0: call-direction head, 3 logits per shot type (rallychain/calls.py), loss at the true type
        self.w_dir = w_dir
        self.dir_head = nn.Linear(d, N_TYPES * 3) if w_dir > 0 else None
        self.w_land, self.ls, self.n_ctx = w_land, ls, n_ctx
        # extra_skip: engineered inputs (ctx beyond the first 9) also go straight to the output state
        self.skip = nn.Sequential(nn.Linear(n_ctx - 9, d), nn.GELU(), nn.Linear(d, d)) if extra_skip and n_ctx > 9 else None
        self.stroke = StrokeEmbed(d, p_mask)
        self.contact = ContactEmbed(d, n_ctx)
        self.start = nn.Parameter(torch.zeros(d))
        self.backbone = Backbone(d, layers, kind=kind, drop=drop, window=window, loops=loops)
        self.use_contact, self.use_pressure = contact, pressure
        self.n_players, self.p_unk = n_players, p_unk
        if n_players:
            self.pemb = nn.Embedding(n_players + 1, 32)  # 0 = unknown
            self.film = nn.Linear(64, 2 * d)
            nn.init.zeros_(self.film.weight); nn.init.zeros_(self.film.bias)
        self.memory = Memory(d) if memory else None
        self.head = ContractHead(d, d)

    def players(self, b):
        hi, op = b["hitter"], b["opponent"]
        if self.training and self.p_unk > 0:
            hi = hi.masked_fill(torch.rand(hi.shape, device=hi.device) < self.p_unk, 0)
            op = op.masked_fill(torch.rand(op.shape, device=op.device) < self.p_unk, 0)
        return torch.cat([self.pemb(hi), self.pemb(op)], -1)

    def forward(self, b):
        se_prev = self.stroke(b["prev_cat"], b["prev_num"], b["prev_known"])
        x = torch.where(b["has_prev"].bool().unsqueeze(-1), se_prev, self.start.expand_as(se_prev))
        ctx = b["ctx"] if self.use_pressure else b["ctx"] * torch.tensor([1.] * 5 + [0.] * 4 + [1.] * (self.n_ctx - 9))
        con_num, con_known, con_cat = b["con_num"], b["con_known"], b["con_cat"]
        if not self.use_contact:
            con_num, con_known, con_cat = con_num * 0, con_known * 0, con_cat * 0
        x = x + self.contact(con_cat, con_num, con_known, ctx)
        if self.n_players:
            g, bb = self.film(self.players(b)).chunk(2, -1)
            x = x * (1 + g) + bb
        h = self.backbone(x, b["pad"])
        if self.memory is not None:
            se_self = self.stroke(b["self_cat"], b["self_num"], b["self_known"])
            h = self.memory(h, se_self, b)
        if self.skip is not None:
            h = h + self.skip(b["ctx"][..., 9:])
        return h

    def dir_probs(self, h):
        return F.softmax(self.dir_head(h).view(*h.shape[:-1], N_TYPES, 3), -1)

    def loss(self, b):
        h = self(b)
        loss, ce, ln = contract_loss(self.head, h, b, self.w_land, self.ls)
        if self.dir_head is not None:
            m = b["dir"] >= 0
            if m.any():
                lg = self.dir_head(h[m]).view(-1, N_TYPES, 3)
                lg = lg[torch.arange(lg.shape[0]), b["y"][m]]
                loss = loss + self.w_dir * F.cross_entropy(lg, b["dir"][m])
        return loss, ce, ln

    @torch.no_grad()
    def predict(self, b):
        h = self(b)
        return F.softmax(self.head.type_logits(h), -1), h


# ---------------------------------------------------------------- B: stroke latents
class VQ(nn.Module):
    def __init__(self, n=128, d=32, beta=0.25):
        super().__init__()
        self.codes = nn.Embedding(n, d)
        nn.init.uniform_(self.codes.weight, -1 / n, 1 / n)
        self.beta = beta

    def forward(self, z):
        dist = (z.unsqueeze(-2) - self.codes.weight).pow(2).sum(-1)
        idx = dist.argmin(-1)
        q = self.codes(idx)
        loss = F.mse_loss(q, z.detach()) + self.beta * F.mse_loss(z, q.detach())
        return z + (q - z).detach(), idx, loss


class StrokeAE(nn.Module):
    """E: full stroke fields -> z. D: z -> every field back (type, flags, heights, areas, coords)."""

    def __init__(self, d=96, zdim=32, p_mask=0.3, vq=0):
        super().__init__()
        self.emb = StrokeEmbed(d, p_mask)
        self.enc = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, zdim))
        self.vq = VQ(vq, zdim) if vq else None
        self.dec = nn.Sequential(nn.Linear(zdim, d), nn.GELU(), nn.Linear(d, d), nn.GELU())
        self.cat_out = nn.ModuleList(nn.Linear(d, n) for n in FULL_CAT_SIZES)
        self.num_out = nn.Linear(d, 16)  # mean + log sigma for 8 coords
        self.head = ContractHead(zdim, d)  # the decoder's own type + landing scorer

    def encode(self, cat, num, known):
        z = self.enc(self.emb(cat, num, known))
        vql, idx = z.new_zeros(()), None
        if self.vq is not None:
            z, idx, vql = self.vq(z)
        return z, idx, vql

    def recon_loss(self, z, cat, num, known):
        g = self.dec(z)
        l = 0
        for i, o in enumerate(self.cat_out):
            l = l + F.cross_entropy(o(g).flatten(0, -2), cat[..., i].flatten(), reduction="mean")
        mu, ls = self.num_out(g).chunk(2, -1)
        ls = ls.clamp(-4, 2)
        kn = known.repeat_interleave(2, -1)
        nll = 0.5 * ((num - mu) / ls.exp()) ** 2 + ls
        rec = l / len(self.cat_out) + (nll * kn).sum() / kn.sum().clamp(min=1)
        # contract head on the stroke's own type and landing (decode-and-score uses this head)
        y = cat[..., 0]; m = y < N_TYPES
        ce = F.cross_entropy(self.head.type_logits(z[m]), y[m]) if m.any() else rec * 0
        lm = m & (known[..., 1] > 0)
        ln = (self.head.land_nll(z[lm], y[lm], num[lm][:, 2:4]).mean() - LOG_JAC) / 10 if lm.any() else rec * 0
        return rec + ce + ln


class LatentNet(nn.Module):
    """B: transformer over z of past strokes, predicts z_hat, decoder head scores the output."""

    def __init__(self, ae: StrokeAE, d=96, layers=3, zdim=32, skip=True, drop=0.1, n_players=0,
                 w_z=0.1, w_rec=0.1, memory=False):
        super().__init__()
        self.ae = ae
        self.zin = nn.Linear(zdim, d)
        self.contact = ContactEmbed(d)
        self.start = nn.Parameter(torch.zeros(d))
        self.backbone = Backbone(d, layers, drop=drop)
        self.zout = nn.Linear(d, zdim)
        # "decode and score": the autoencoder's own head scores z_hat; with skip, a fresh head
        # also sees the transformer state (ablation)
        self.head = ContractHead(zdim + d, d) if skip else ae.head
        self.skip, self.w_z, self.w_rec = skip, w_z, w_rec
        self.n_players = n_players
        if n_players:
            self.pemb = nn.Embedding(n_players + 1, 32)
            self.film = nn.Linear(64, 2 * d)
            nn.init.zeros_(self.film.weight); nn.init.zeros_(self.film.bias)
        self.memory = Memory(d) if memory else None
        self.mem_stroke = StrokeEmbed(d) if memory else None

    def forward(self, b):
        z_prev, _, vql = self.ae.encode(b["prev_cat"], b["prev_num"], b["prev_known"])
        x = torch.where(b["has_prev"].bool().unsqueeze(-1), self.zin(z_prev),
                        self.start.expand(*z_prev.shape[:2], -1))
        c = self.contact(b["con_cat"], b["con_num"], b["con_known"], b["ctx"])
        x = x + c
        if self.n_players:
            hi, op = b["hitter"], b["opponent"]
            if self.training:
                hi = hi.masked_fill(torch.rand(hi.shape) < 0.15, 0)
                op = op.masked_fill(torch.rand(op.shape) < 0.15, 0)
            g, bb = self.film(torch.cat([self.pemb(hi), self.pemb(op)], -1)).chunk(2, -1)
            x = x * (1 + g) + bb
        h = self.backbone(x, b["pad"])
        if self.memory is not None:
            h = self.memory(h, self.mem_stroke(b["self_cat"], b["self_num"], b["self_known"]), b)
        z_hat = self.zout(h)
        hz = torch.cat([z_hat, h], -1) if self.skip else z_hat
        return hz, z_hat, vql

    def loss(self, b):
        hz, z_hat, vql = self(b)
        tot, ce, ln = contract_loss(self.head, hz, b)
        # z_hat should be the latent of the stroke that is actually played
        valid = ~b["pad"]
        z_true, _, vq2 = self.ae.encode(b["self_cat"], b["self_num"], b["self_known"])
        lz = F.mse_loss(z_hat[valid], z_true[valid].detach())
        lrec = self.ae.recon_loss(z_true[valid], b["self_cat"][valid], b["self_num"][valid],
                                  b["self_known"][valid])
        return tot + self.w_z * lz + self.w_rec * lrec + vql + vq2, ce, ln

    @torch.no_grad()
    def predict(self, b):
        hz, _, _ = self(b)
        return F.softmax(self.head.type_logits(hz), -1), hz
