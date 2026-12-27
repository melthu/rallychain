"""Who wins the rally, read from the 3D rally so far: the whole-rally network with one more output.

    python scripts/eval/rally_win.py --prep PREP.pkl --tag TAG --folds 0 [--start DIR/NAME_s0_f{f}.pt] [--mode tune|probe|scratch]

PREP comes from scripts/eval/win_prep.py. Every 0.1 s step from the first hit to 1.9 s after the latest one is a training
moment (rally clips stop 2 s after the last hit, so later steps would tell that more hits come). The network is never told
when the next hit comes, how long the rally is, or anything after the step. Each rally is read from both sides and the
win logit is head(near's view) - head(far's view), so the two chances always sum to 1. --start: weights of the next-shot network
trained without the held-out fold (scripts/eval/rally_next.py). Side outputs while training: how the shot in the air ends.
Forecasts are saved for every step of the held-out rallies (chance that the near player wins).
"""
import argparse
import os
import pickle
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from rallychain.eval.models import _inner_es  # noqa: E402
from rallychain.flight.rally_net import RallyNet  # noqa: E402

CLIP, T0 = 1.9, time.time()


class WinNet(nn.Module):
    def __init__(self, sizes, n_motion, a):
        super().__init__(); D = 2 * a.d
        self.body = RallyNet(sizes, n_motion, a.d, a.blocks, drop=a.drop, memory=a.memory)
        self.win = nn.Sequential(nn.LayerNorm(D), nn.Dropout(a.head_drop), nn.Linear(D, a.hidden), nn.GELU(), nn.Dropout(a.head_drop), nn.Linear(a.hidden, 1))

    def forward(self, tok):                       # tok: near views, then far views of the same rallies
        h = self.body(tok); w = self.win(h)[..., 0]; n = len(w) // 2; return w[:n] - w[n:], self.body.out_end(h)


def fit(Z, f, a):
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); st, en, view = Z["st"], Z["en"], Z["view"]; rm, won = Z["rally_match"], Z["near_won"]
    fold = np.array([Z["fold"][m] for m in rm]); ok = won >= 0; es = set(_inner_es(Z["d"].match[Z["d"].fold != f].to_numpy(), f)); inner = np.isin(rm, list(es))
    sets = [np.flatnonzero(ok & m) for m in ((fold != f) & ~inner, (fold != f) & inner, fold == f)]; use = (Z["hit"] >= 0) & (Z["since"] <= CLIP); rid = Z["X"].rally_id.to_numpy(); over = np.r_[rid[1:] != rid[:-1], True][np.maximum(Z["hit"], 0)]; weigh = torch.from_numpy(np.where(over, a.after, 1.0).astype(np.float32)); lastuse = np.array([s + np.flatnonzero(use[s:e])[-1] + 1 if use[s:e].any() else s for s, e in zip(st, en)])
    net = WinNet([t.shape[1] for t in view[0][0]], view[0][1].shape[1], a)
    if a.start:
        net.body.load_state_dict(torch.load(a.start.format(f=f)))
    if a.mode == "probe":
        for p in net.body.parameters():
            p.requires_grad_(False)

    def batches(rs, shuffle):
        n = (lastuse - st)[rs]; rs, n = rs[n > 0], n[n > 0]; o = np.argsort(n * (rng.uniform(0.85, 1.15, len(n)) if shuffle else 1)); out, c = [], []
        for i in o:
            if c and (len(c) + 1) * max(n[i], n[c].max()) > a.batch:
                out.append(rs[c]); c = []
            c.append(i)
        out.append(rs[c]); return [out[i] for i in rng.permutation(len(out))] if shuffle else out

    def get(b):
        T = max(lastuse[r] - st[r] for r in b); B = len(b); tok = [torch.zeros(2 * B, T, t.shape[1]) for t in view[0][0]]; ix = torch.full((B, T), -1)
        for i, r in enumerate(b):
            s, e = st[r], lastuse[r]; ix[i, :e - s] = torch.arange(s, e)
            for v in (0, 1):
                for k, t in enumerate(view[v][0]):
                    tok[k][v * B + i, :e - s] = torch.from_numpy(t[s:e])
        on = (ix >= 0) & torch.from_numpy(use)[ix.clamp(min=0)]; return tok, ix, on

    def loss(b, train):
        tok, ix, on = get(b); B = len(b)
        if train and a.aug:
            tok = [(t + 0.3 * a.aug * torch.randn_like(t) * (t != 0)) * (torch.rand(t.shape[0], t.shape[1], 1) > a.aug) for t in tok]
        w, e = net(tok); y = torch.from_numpy(won[b].astype(np.float32))[:, None].expand_as(w); k = torch.from_numpy(Z["ends"])[ix.clamp(min=0)]; k = torch.where(on, k, -1).repeat(2, 1)
        # one vote per rally and second, long rallies capped, so that a few very long ones do not decide the fit
        n = on.sum(1, keepdim=True).clamp(min=1); W = on / n * n.clamp(max=a.cap * 10) * weigh[ix.clamp(min=0)]; L = (Fn.binary_cross_entropy_with_logits(w, y, reduction="none") * W).sum() / W.sum()
        return L, a.end_w * Fn.cross_entropy(e[k >= 0], k[k >= 0]) if a.end_w else 0 * L, W.sum()
    d = Z["d"]; seen = (d.step >= 0).to_numpy(); some = np.random.default_rng(0).permutation(sets[0])[:len(sets[2])]; hist = []

    def at_hits(rs):                               # log loss just before each ShuttleSet stroke of these rallies, by strokes still to come (0, 1, 2-3, 4+), without dropout or noise
        net.eval(); p = np.full(len(use), np.nan)
        with torch.no_grad():
            for b in batches(rs, False):
                tok, ix, _ = get(b); w = net(tok)[0].sigmoid(); m = ix >= 0; p[ix[m].numpy()] = w[m].numpy()
        k = np.flatnonzero(seen & d.R.isin(rs).to_numpy()); q = p[d.step.to_numpy()[k]]; q = np.where(d.far.to_numpy()[k], 1 - q, q); k, q = k[np.isfinite(q)], q[np.isfinite(q)]; l = -np.log(np.where(d.win.to_numpy()[k] == 1, q, 1 - q).clip(1e-6)); g = np.digitize(d.to_end.to_numpy()[k], [1, 2, 4])
        return [l.mean(), *(l[g == j].mean() for j in range(4))]
    if a.curve:
        hist.append([at_hits(some), at_hits(sets[2])])
    if a.mode == "tune":
        old = list(net.body.parameters()); groups = [dict(params=old, lr=a.lr * a.keep), dict(params=net.win.parameters())]
    else:
        groups = [dict(params=[p for p in net.parameters() if p.requires_grad])]
    opt = torch.optim.AdamW(groups, lr=a.lr, weight_decay=a.wd); n = len(batches(sets[0], True)); sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 100) * max(0.03, 0.5 * (1 + np.cos(np.pi * min(1, s / (n * a.epochs)))))); best, bad = 1e9, 0; state = {k: v.clone() for k, v in net.state_dict().items()}
    for ep in range(a.epochs):
        net.train(); tr = []
        for b in batches(sets[0], True):
            L, E, _ = loss(b, True); opt.zero_grad(); (L + E).backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step(); tr.append([float(L), float(E)])
        net.eval()
        with torch.no_grad():
            v = np.array([[float(q) for q in loss(b, False)] for b in batches(sets[1], False)]); v = (v[:, :2] * v[:, 2:]).sum(0) / v[:, 2].sum()
        print(f"  fold {f} ep {ep} inner win {v[0]:.4f} end {v[1]:.4f} | train {np.mean(tr, 0).round(4)} ({time.time() - T0:.0f}s)", flush=True)
        if a.curve:                                # for the picture only: the held-out fold never picks the epoch
            hist.append([at_hits(some), at_hits(sets[2])]); print(f"    at the hits: training rallies {hist[-1][0][0]:.4f}, held-out {hist[-1][1][0]:.4f}", flush=True); os.makedirs("/tmp/rallywin", exist_ok=True); np.save(f"/tmp/rallywin/{a.tag}_s{a.seed}_f{f}_curve.npy", hist)
        if v[0] < best - 1e-5:
            best, bad, state = v[0], 0, {k: q.clone() for k, q in net.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
    net.load_state_dict(state); net.eval(); out = np.full(len(use), np.nan, np.float32)
    with torch.no_grad():
        for b in batches(sets[2], False):
            tok, ix, on = get(b); w = net(tok)[0].sigmoid(); m = ix >= 0; out[ix[m].numpy()] = w[m].numpy()
    os.makedirs("/tmp/rallywin", exist_ok=True); torch.save(state, f"/tmp/rallywin/{a.tag}_s{a.seed}_f{f}.pt"); np.savez_compressed(f"/tmp/rallywin/{a.tag}_s{a.seed}_f{f}.npz", p_near=out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--prep", required=True); ap.add_argument("--tag", required=True); ap.add_argument("--start", default=""); ap.add_argument("--mode", default="tune", choices=["tune", "probe", "scratch"])
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4]); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--threads", type=int, default=1); ap.add_argument("--memory", type=int, default=0)
    ap.add_argument("--d", type=int, default=64); ap.add_argument("--blocks", type=int, default=2); ap.add_argument("--drop", type=float, default=0.2); ap.add_argument("--head-drop", type=float, default=0.3); ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--keep", type=float, default=0.2, help="learning rate of the body, as a share of the head's"); ap.add_argument("--wd", type=float, default=0.05); ap.add_argument("--aug", type=float, default=0.1); ap.add_argument("--end-w", type=float, default=0.2)
    ap.add_argument("--curve", action="store_true", help="also save the log loss at the hits after every epoch, on training and on held-out rallies"); ap.add_argument("--after", type=float, default=0.0, help="weight of moments after the rally's last hit: the forecasts asked for all come before a hit"); ap.add_argument("--cap", type=float, default=15, help="seconds after which a longer rally no longer weighs more"); ap.add_argument("--batch", type=int, default=2500); ap.add_argument("--epochs", type=int, default=8); ap.add_argument("--patience", type=int, default=3)
    a = ap.parse_args(); torch.set_num_threads(a.threads); Z = pickle.load(open(a.prep, "rb"))
    for f in a.folds:
        fit(Z, f, a)


if __name__ == "__main__":
    main()
