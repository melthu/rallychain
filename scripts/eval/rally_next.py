"""Next call from the whole rally so far, one network, a forecast at every moment (rallychain/flight/rally_net.py).

    python scripts/eval/track_live.py ... --out live.npz
    python scripts/eval/rally_next.py --file XHAT.csv --live live.npz --tag TAG --heads flight motion --memory 0 --folds 0

Targets, folds and inner early-stop matches as scripts/eval/flight_next.py. Trained on every step between the opponent's
hit and the player's own hit, scored at the last step at least 0.1 s ("hit") and 0.3 s ("early") before it; steps are
0.1 s apart. Nothing read at the contact itself, no shot types, player names or earlier rallies. --memory: steps the time
attention reaches back (0 = whole rally). The read-out is told the seconds left until the hit, as every other model
here is by its cutoff; it is hidden in 30% of training steps, and
forecasts made without it are saved as <moment>_untold: the live case, where nobody knows when the hit will come. --pre: a first stage on
the same matches that only learns where players and shuttle will be up to 1 s later, before the call is trained. Saves P (18 types) and dir_head per fold and moment; --merge scores them.
--heads outcome: also how the shot in the air ends, by ShuttleSet.
--heads hit: also when the next hit comes and by whom. <moment>_timed then averages the call over the predicted time in
place of the true one, and /tmp/rallynet/<tag>_s<seed>_f<fold>_steps.npz holds every step's forecasts, true, predicted and hidden time.
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as Fn

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from rallychain import calls as C  # noqa: E402
from rallychain.eval import ledger  # noqa: E402
from rallychain.eval.models import _inner_es  # noqa: E402
from rallychain.eval.scorers import check_gates, score_g1  # noqa: E402
from rallychain.flight.rally_net import HIT_BINS, RallyNet  # noqa: E402
from rallychain.flight.seq import FLIGHT, build, flight_vec, simulate  # noqa: E402
from rallychain.nn.seq import add_frames  # noqa: E402
from rallychain.sim.end_model import outcome_labels  # noqa: E402
from rallychain.splits import N_FOLDS, assert_no_canary, assert_no_test  # noqa: E402
from rallychain.xhat_gap import label_table  # noqa: E402

CLIP = 1.9                                       # rally clips stop 2 s after the last hit, so later steps would tell that more hits come
LEADS, NB, AHEAD = {"hit": 0.1, "early": 0.3}, 24, 3
FAR_AHEAD = (1, 3, 6, 10)                        # steps ahead the first stage (--pre) has to say where everything will be
TRACK = [(0, [0, 1, *range(4, 30)]), (1, [0, 1, *range(4, 30)]), (2, [8, 9, 10, 11])]   # its targets in the tokens: feet and joints of both players, sight line to the shuttle
DIV = np.array([1.5, 3.0, 1.5, 5.0, 8.0, 5.0])   # rough scales of shuttle x, y, z and speeds


def load(a):
    x = pd.read_csv(a.file); lab = label_table("A", x.match.unique()); x = x[x.match.isin(set(lab.match))]; assert_no_test(lab.match); assert_no_canary(lab.match)
    D = build(lab, x); q, X = D["q"], D["x"]; cl = C.labels(add_frames(lab)); at = lab.index.get_indexer(q.lab_idx); yd = np.where(cl["call"][at] >= 0, cl["dir"][at], -1)
    z = np.load(a.live); L = {k: z[k] for k in z.files}; far = (X.side == "far").to_numpy(); fr, fps = X.frame.to_numpy(float), X.fps.to_numpy(float)
    assert (X.match.unique() == L["matches"]).all()
    n = len(L["frame"]); key = L["match"] * 100000 + L["set"] * 1000 + L["rally"]; st = np.flatnonzero(np.r_[True, key[1:] != key[:-1]]); en = np.r_[st[1:], n]
    where = {(L["matches"][L["match"][s]], L["set"][s], L["rally"][s]): r for r, s in enumerate(st)}
    # where the whole flight later puts the shuttle at each step: a training target, never an input
    h = L["hit"]; F = np.where(D["usable"][:, None], X[FLIGHT].to_numpy(float), np.nan); later = np.full((n, 3), np.nan); dur = X.f3_dur.to_numpy(float)
    ok = np.flatnonzero((h >= 0) & np.isfinite(F[np.maximum(h, 0)]).all(1) & (L["since"] <= dur[np.maximum(h, 0)])); p0, v0 = flight_vec(F[h[ok]]); s = np.where(far[h[ok]], -1.0, 1.0)
    later[ok] = simulate(p0, v0, t=L["since"][ok], tmax=3.2, dt=1 / 60)["at_t"] * np.c_[s, s, np.ones(len(ok))]
    # the flight before the one in the air, complete by now: launch and end point in court axes
    j = h - 1; rid = X.rally_id.to_numpy(); ok = np.flatnonzero((h >= 1) & (rid[np.maximum(j, 0)] == rid[np.maximum(h, 0)])); ok = ok[np.isfinite(F[j[ok]]).all(1)]
    done = np.full((n, 9), np.nan); p0, v0 = flight_vec(F[j[ok]]); s = np.where(far[j[ok]], -1.0, 1.0)[:, None]; e = X[["end_x", "end_past", "end_z"]].to_numpy(float)[j[ok]]
    done[ok] = np.c_[p0 * np.c_[s, s, s ** 2], v0 * np.c_[s, s, s ** 2], e[:, :1], e[:, 1:2] * s, e[:, 2:]]
    first = np.isin(np.arange(n), st); prev = lambda v: np.where(first.reshape((-1,) + (1,) * (v.ndim - 1)), np.nan, np.roll(v, 1, 0))  # noqa: E731
    by_far = np.where(h >= 0, far[np.maximum(h, 0)], False); view = []
    for me in (0, 1):                                    # the rally from the near and from the far player's side
        g = -1.0 if me else 1.0; tok = []
        for p in (me, 1 - me):
            f = L["feet"][:, p] * g; tok.append(np.concatenate([f / 3, (f - prev(f)) * 3, (L["body"][:, p] * [g, 1.0]).reshape(n, -1) * 2, np.isfinite(L["body"][:, p, :, :1]).mean(1)], 1))
        S = L["shuttle"][:, :6] * [g, g, 1, g, g, 1]; W = L["sight"][:, [2, 3, 0, 1] if me else [0, 1, 2, 3]] * [g, 1, g, 1]
        tok.append(np.c_[S / DIV, L["shuttle"][:, 6:] / 2, np.minimum(L["since"], 3)[:, None], W / 3, W - prev(W), done * np.tile([g, g, 1], 3) / np.r_[DIV, DIV[:3]], np.isfinite(done[:, 0]), L["seen"], np.isfinite(S[:, 0]), h >= 0, (by_far == me) & (h >= 0)])
        nxt = lambda v: np.where((np.arange(n) + AHEAD < en[np.searchsorted(st, np.arange(n), "right") - 1])[:, None], np.roll(v, -AHEAD, 0) - v, np.nan)  # noqa: E731
        m = np.c_[nxt(L["feet"][:, me] * g), nxt(L["feet"][:, 1 - me] * g), nxt(W) / 2, later * [g, g, 1] / DIV[:3]]
        if me == 0:                                      # one scale for both sides, from the rally's own spread (no labels)
            sc = [(np.nanmean(t, 0), np.nanstd(t, 0) + 1e-3) for t in tok]
        tok = [(t - c) / d for t, (c, d) in zip(tok, sc)]
        view.append(([np.clip(np.nan_to_num(t), -5, 5).astype(np.float32) for t in tok], m.astype(np.float32)))
    # targets on steps: next hit of "me", from the step after the hit before it
    N = len(q); lf = lab.frame_num.to_numpy(float)[at]; hit = q.hit.to_numpy(); Y = np.full((2, n), -1); read = {k: np.full((N, 2), -1) for k in LEADS}; left = np.full((2, n), np.nan, np.float32)
    start, hist = q.start.to_numpy(), q.n_hist.to_numpy()
    for t, r in enumerate(zip(q.rally_id, D["match"], lab.set.to_numpy()[at], lab.rally.to_numpy()[at])):
        R = where.get(r[1:])
        k = hit[t]; j = k - 1 if k >= 0 else start[t] + hist[t] - 1; j = j if j >= max(start[t], 0) and hist[t] > 0 else -1     # the hit before
        if R is None:
            continue
        me = int(far[k]) if k >= 0 else int(not far[j]) if j >= 0 else 0; f1 = fr[k] if k >= 0 else lf[t]; rate = fps[max(k, 0)] if k >= 0 else np.nanmedian(fps)
        s = np.arange(st[R], en[R]); lead = (f1 - L["frame"][s]) / rate; after = L["frame"][s] >= (fr[j] if j >= 0 else -1e9)
        use = s[after & (lead >= LEADS["hit"] - 0.01)]
        for m, c in LEADS.items():
            u = s[after & (lead >= c - 0.01)]; u = u if len(u) else use[:1] if len(use) else s[lead >= -0.01][-1:]
            read[m][t] = (me, u[-1]) if len(u) else (me, s[0])
        Y[me, use] = t; left[me, use] = lead[np.searchsorted(s, use)]
    V = np.where(D["good"][:, None], D["F"][np.maximum(hit, 0)][:, 3:6], np.nan) if "good" in D else np.where(((hit >= 0) & D["usable"][np.maximum(hit, 0)])[:, None], F[np.maximum(hit, 0)][:, 3:6], np.nan)
    # next hit perception found after each step, and whose it is (first stage only)
    follow = np.full(n, np.nan); follow_far = np.zeros(n, bool); jn = h + 1; ok = np.flatnonzero((h >= 0) & (jn < len(X))); ok = ok[rid[jn[ok]] == rid[h[ok]]]
    follow[ok] = np.maximum((fr[jn[ok]] - L["frame"][ok]) / fps[jn[ok]], 0); follow_far[ok] = far[jn[ok]]
    lasth = np.r_[rid[1:] != rid[:-1], True]; over = (h >= 0) & lasth[np.maximum(h, 0)]                 # no hit after this one
    # how the shot in the air ends, from ShuttleSet: the last labelled stroke at or before each step
    ends = np.full(n, -1); W = lab.assign(o=outcome_labels(lab)).sort_values("frame_num", kind="stable").groupby(["match", "set", "rally"])
    for key_, d in W:
        R = where.get(key_)
        if R is not None:
            s = np.arange(st[R], en[R]); i = np.searchsorted(d.frame_num.to_numpy(float), L["frame"][s], "right") - 1; ends[s] = np.where((i >= 0) & (L["since"][s] <= CLIP), d.o.to_numpy()[np.maximum(i, 0)], -1)
    last = np.array([max([-1] + [read["hit"][t, 1] for t in ts]) for ts in pd.Series(np.arange(N)).groupby(np.searchsorted(st, read["hit"][:, 1], "right") - 1).apply(list).reindex(range(len(st))).apply(lambda v: v if isinstance(v, list) else [])])
    return dict(D, view=view, st=st, stop=en, next=follow, next_far=follow_far, over=over, late=L["since"] > CLIP, ends=ends, end=last + 1, Y=Y, left=left, read=read, yd=yd, V=V, rally_match=L["matches"][L["match"][st]]), lab


def fit(D, f, a):
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); fold, y, yd = D["fold"], torch.tensor(D["y"]), torch.tensor(D["yd"])
    ms = np.unique(D["match"][fold != f]); es = set(_inner_es(D["match"][fold != f], f)); rm = D["rally_match"]; live = D["end"] > D["st"]
    sets = [np.flatnonzero(live & np.isin(rm, [m for m in ms if (m in es) == e])) for e in (False, True)] + [np.flatnonzero(live & np.isin(rm, np.unique(D["match"][fold == f])))]
    V = D["V"]; tr = np.isin(D["match"], [m for m in ms if m not in es]) & np.isfinite(V).all(1); edge = [np.quantile(V[tr, c], np.linspace(0, 1, NB + 1)[1:-1]) for c in range(3)]
    B = torch.tensor(np.where(np.isfinite(V).all(1)[:, None], np.stack([np.digitize(V[:, c], edge[c]) for c in range(3)], 1), -1))
    net = RallyNet([t.shape[1] for t in D["view"][0][0]], D["view"][0][1].shape[1], a.d, a.blocks, drop=a.drop, memory=a.memory, bins=NB)

    def batches(rs, shuffle, end=D["end"]):
        p = np.array([(r, v) for r in rs for v in (0, 1)]); n = (end - D["st"])[p[:, 0]]; o = np.argsort(n * (rng.uniform(0.85, 1.15, len(n)) if shuffle else 1)); out, c = [], []
        for i in o:
            if c and (len(c) + 1) * max(n[i], max(n[c])) > a.batch:
                out.append(p[c]); c = []
            c.append(i)
        out.append(p[c]); return [out[i] for i in rng.permutation(len(out))] if shuffle else out

    def get(b, end=D["end"]):
        T = max(end[r] - D["st"][r] for r, _ in b); tok = [torch.zeros(len(b), T, t.shape[1]) for t in D["view"][0][0]]; ix = torch.full((len(b), T), -1)
        for i, (r, v) in enumerate(b):
            s, e = D["st"][r], end[r]; ix[i, :e - s] = torch.arange(s, e)
            for k, t in enumerate(D["view"][v][0]):
                tok[k][i, :e - s] = torch.from_numpy(t[s:e])
        return tok, ix, torch.tensor(b[:, 1])

    def read_out(tok, lead=None):            # half precision pays off on CPU from width 128 up; heads and losses stay in full
        with torch.autocast("cpu", torch.bfloat16, enabled=a.bf16):
            return net(tok, lead).float()

    def blur(tok, k):                        # hide whole tokens for a moment, blur the numbers a little, as a noisy detector would
        return [(t + 0.3 * k * torch.randn_like(t) * (t != 0)) * (torch.rand(t.shape[0], t.shape[1], 1) > k) for t in tok] if k and net.training else tok

    def hide(tok, k):                        # and lose one object for a stretch of up to a second
        B, T = tok[0].shape[:2]; at = torch.arange(T)
        for t in tok if k and net.training else ():
            for _ in range(max(1, T // 50)):
                s = torch.randint(0, T, (B, 1)); t *= ~((at >= s) & (at < s + torch.randint(3, 11, (B, 1))) & (torch.rand(B, 1) < 2 * k))[..., None]
        return tok

    def next_hit(vn, xn):                    # class of the next hit at each step: 0.1 s bin and side, or the rally is over; -1 = not known
        a_, b_ = D["left"][vn, xn], D["left"][1 - vn, xn]; mine = np.where(np.isfinite(a_) | np.isfinite(b_), np.isfinite(a_), D["next_far"][xn] == (vn == 1))
        u = np.where(np.isfinite(a_), a_, np.where(np.isfinite(b_), b_, D["next"][xn])); k = np.minimum(np.nan_to_num(u) * 10 + 1e-3, HIT_BINS - 1).astype(int) + HIT_BINS * mine
        return np.where(D["late"][xn], -1, np.where(np.isfinite(u), k, np.where(D["over"][xn], 2 * HIT_BINS, -1)))

    def pretrain():
        """First stage, no call labels: from the rally so far, where both players' joints and the shuttle will be 0.1 to 1 s
        from now, and when and whose the next hit is. Every step of the training matches; the held-out fold is left out."""
        rs = [np.flatnonzero(np.isin(rm, [m for m in ms if (m in es) == e])) for e in (False, True)]; ahead = torch.nn.Linear(2 * a.d, len(FAR_AHEAD) * sum(len(c) for _, c in TRACK)); par = [*net.parameters(), *ahead.parameters()]
        n = len(batches(rs[0], True, D["stop"])); opt = torch.optim.AdamW(par, lr=a.lr, weight_decay=0.05); sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 300) * max(0.03, 0.5 * (1 + np.cos(np.pi * min(1, s / (n * a.pre))))))

        def step(b):
            tok, ix, v = get(b, D["stop"]); now = torch.cat([tok[k][..., c] for k, c in TRACK], -1); on = ix >= 0; T = now.shape[1]
            h = read_out(hide(blur(tok, a.pre_aug), a.pre_aug)); out = ahead(h).chunk(len(FAR_AHEAD), -1); L = {}
            for o, k in zip(out, FAR_AHEAD):     # zero = not seen
                if T > k:
                    y1, y0 = now[:, k:], now[:, :-k]; m = (y1 != 0) & (y0 != 0); L[f"+{k / 10}"] = Fn.smooth_l1_loss(o[:, :-k][m], (y1 - y0)[m], beta=0.3)
            vn, xn = v[:, None].expand(-1, T)[on].numpy(), ix[on].numpy(); k = torch.from_numpy(next_hit(vn, xn)); o = k >= 0
            L["hit"] = 0.1 / max(int(o.sum()), 1) * Fn.cross_entropy(net.out_hit(h[on][o]), k[o], reduction="sum"); return L
        for ep in range(a.pre):
            said = []
            for e in (0, 1):
                net.train(e == 0); run = {}; bs = batches(rs[e], e == 0, D["stop"])
                with torch.set_grad_enabled(e == 0):
                    for b in bs:
                        L = step(b)
                        if e == 0:
                            opt.zero_grad(); sum(L.values()).backward(); torch.nn.utils.clip_grad_norm_(par, 1.0); opt.step(); sch.step()
                        for k, u in L.items():
                            run[k] = run.get(k, 0) + float(u) / len(bs)
                said.append(" ".join(f"{k} {u:.3f}" for k, u in run.items()))
            print(f"   first stage {ep} inner {said[1]} | train {said[0]} ({time.time() - T0:.0f}s)", flush=True)

    def how_it_ends(h, xn, w):
        k = torch.from_numpy(D["ends"][xn]); o = k >= 0; return w / max(int(o.sum()), 1) * Fn.cross_entropy(net.out_end(h[o]), k[o], reduction="sum")

    span = D["stop"] if "hit" in a.heads else D["end"]     # the hit head also learns from the steps after the last call

    def loss(b):
        tok, ix, v = get(b, span); tok = blur(tok, a.aug)
        on = ix >= 0; vv = v[:, None].expand(-1, on.shape[1]).numpy(); xx = ix.clamp(min=0).numpy(); tell = torch.from_numpy(np.where(on.numpy(), D["left"][vv, xx], np.nan)); tell[torch.rand(tell.shape) < 0.3] = torch.nan
        h = read_out(tok, tell); h, ix = h[on], ix[on]; v = v[:, None].expand(-1, on.shape[1])[on]; vn, xn = v.numpy(), ix.numpy()
        t = D["Y"][vn, xn]; m = torch.from_numpy(t >= 0); t = torch.from_numpy(t)[m]; w = torch.from_numpy(np.where(D["left"][vn, xn] <= 0.55, 1.0, a.far).astype(np.float32))[m]; g = h[m]; W = w.sum()
        L = {"type": (Fn.cross_entropy(net.out_type(g), y[t], reduction="none") * w).sum() / W}; e = g + net.te(y[t]); o = yd[t] >= 0
        L["dir"] = (Fn.cross_entropy(net.out_dir(e[o]), yd[t][o], reduction="none") * w[o]).sum() / W
        if "flight" in a.heads:
            o = B[t][:, 0] >= 0; L["flight"] = 0.3 * (Fn.cross_entropy(net.out_flight(e[o]).reshape(-1, NB), B[t][o].reshape(-1), reduction="none").reshape(-1, 3).sum(1) * w[o]).sum() / W
        if "motion" in a.heads:
            M = torch.from_numpy(np.where(vn[:, None] == 0, D["view"][0][1][xn], D["view"][1][1][xn])); o = torch.isfinite(M); L["motion"] = Fn.smooth_l1_loss(net.out_motion(h)[o], M[o], beta=0.3)
        if "outcome" in a.heads:
            L["end"] = how_it_ends(h, xn, a.end_w)
        if "hit" in a.heads:
            k = torch.from_numpy(next_hit(vn, xn)); o = k >= 0; L["hit"] = a.hit_w / max(int(o.sum()), 1) * Fn.cross_entropy(net.out_hit(h[o]), k[o], reduction="sum")
        return L

    def forecast(rs, told=True):
        out = {m: (np.zeros((len(y), 18), np.float32), np.zeros((len(y), 18, 3), np.float32), np.zeros(len(y), bool)) for m in LEADS}; at = {m: {(int(v), int(s)): [] for v, s in D["read"][m]} for m in LEADS}
        for m in LEADS:
            for t, (v, s) in enumerate(D["read"][m]):
                at[m][int(v), int(s)].append(t)
        net.eval()
        with torch.no_grad():
            for b in batches(rs, False):
                tok, ix, v = get(b)
                for m in LEADS:
                    h = read_out(tok, torch.full(ix.shape, LEADS[m] + 0.03) if told else None)
                    pos = [(i, s - D["st"][r], t) for i, (r, vv) in enumerate(b) for s in range(D["st"][r], D["end"][r]) for t in at[m].get((int(vv), s), ())]
                    if pos:
                        i, s, t = map(np.array, zip(*pos)); g = h[torch.from_numpy(i), torch.from_numpy(s)]; P, Q, S = out[m]; S[t] = True
                        P[t] = net.out_type(g).softmax(-1).numpy(); Q[t] = torch.stack([net.out_dir(g + net.te.weight[k]).softmax(-1) for k in range(18)], 1).numpy()
        return out

    def timed(z, raw):
        """The call when nobody says when the hit comes: averaged over the predicted time to my own next hit."""
        k = net.out_hit(net.read(z, raw, torch.full(z.shape[:1], torch.nan))).softmax(-1); own = k[:, HIT_BINS:2 * HIT_BINS]; w = own / own.sum(1, keepdim=True).clamp(min=1e-9); P = Q = 0
        for i in range(HIT_BINS):
            p, q = calls(net.read(z, raw, torch.full(z.shape[:1], max(0.1, 0.1 * i + 0.05)))); P = P + w[:, i, None] * p; Q = Q + (w[:, i, None] * p)[..., None] * q
        return P, Q / P[..., None].clamp(min=1e-12), k

    def calls(g):
        return net.out_type(g).softmax(-1), torch.stack([net.out_dir(g + net.te.weight[k]).softmax(-1) for k in range(18)], -2)

    def every_step(rs):
        """Every step of the held-out rallies, not only the ones picked from the known hit."""
        net.eval(); out = []
        with torch.no_grad():
            for b in batches(rs, False, D["stop"]):
                tok, ix, v = get(b, D["stop"]); on = ix >= 0; raw = torch.cat(tok, -1)[on]
                with torch.autocast("cpu", torch.bfloat16, enabled=a.bf16):
                    z = net.look(tok)
                z = z.float()[on]; xn = ix[on].numpy(); vn = v[:, None].expand(-1, ix.shape[1])[on].numpy(); t = D["Y"][vn, xn]; o = t >= 0; L = D["left"][vn, xn]; P, Q, k = timed(z, raw); d = dict(step=xn, view=vn, target=t, left=L, hit=next_hit(vn, xn), P_hit=k.numpy(), end=D["ends"][xn], P_end=net.out_end(net.read(z, raw, torch.full(z.shape[:1], torch.nan))).softmax(-1).numpy())
                for n_, (p, q) in dict(timed=(P[o], Q[o]), told=calls(net.read(z[o], raw[o], torch.from_numpy(L[o]))), untold=calls(net.read(z[o], raw[o], torch.full((int(o.sum()),), torch.nan)))).items():
                    d[f"P_{n_}"], d[f"Q_{n_}"] = p.numpy().astype(np.float16), q.numpy().astype(np.float16)
                out.append(d)
        return {k: np.concatenate([d[k] for d in out]) for k in out[0]}

    def score(o, ids):
        P, Q, S = o; ids = ids[S[ids]]; k = ids[D["yd"][ids] >= 0]; return -np.log(P[ids, D["y"][ids]] + 1e-9).mean(), -np.log(Q[k, D["y"][k], D["yd"][k]] + 1e-9).mean()
    first = f"/tmp/rallynet/{a.pre_tag or a.tag}_s{a.seed}_f{f}_first.pt"; os.makedirs("/tmp/rallynet", exist_ok=True)
    if a.pre_tag:
        net.load_state_dict(torch.load(first), strict=False)      # a head added since then starts fresh
    elif a.pre:
        pretrain(); torch.save(net.state_dict(), first)
    for u in net.modules():                  # the call has far fewer targets than movement, so it may need more dropout
        if isinstance(u, torch.nn.Dropout) or hasattr(u, "qkv"):
            u.p = a.call_drop or a.drop
    old = [w for k, w in net.named_parameters() if k.startswith(("inp", "kind", "blocks", "norm"))]; new = [w for k, w in net.named_parameters() if not k.startswith(("inp", "kind", "blocks", "norm"))]
    n = len(batches(sets[0], True, span)); opt = torch.optim.AdamW([dict(params=old, lr=a.lr * (a.keep if a.pre or a.pre_tag else 1)), dict(params=new)], lr=a.lr, weight_decay=0.05); sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 300) * max(0.03, 0.5 * (1 + np.cos(np.pi * min(1, s / (n * a.epochs))))))
    ei = np.flatnonzero(np.isin(D["match"], list(es))); best, bad = 1e9, 0
    for ep in range(a.epochs):
        net.train(); run = {}
        for b in batches(sets[0], True, span):
            L = loss(b); opt.zero_grad(); sum(L.values()).backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
            for k, v in L.items():
                run[k] = run.get(k, 0) + float(v) / n
        o = forecast(sets[1]); v = [score(o[m], ei) for m in LEADS]; s = sum(map(sum, v))
        print(f"   ep {ep} inner " + " ".join(f"{m} {p:.4f}+{q:.4f}" for m, (p, q) in zip(LEADS, v)) + " | train " + " ".join(f"{k} {u:.3f}" for k, u in run.items()) + f" ({time.time() - T0:.0f}s)", flush=True)
        if s < best - 1e-4:
            best, bad, state = s, 0, {k: w.clone() for k, w in net.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
    net.load_state_dict(state); torch.save(state, f"/tmp/rallynet/{a.tag}_s{a.seed}_f{f}.pt"); out = [forecast(sets[2]), forecast(sets[2], False)]
    if "hit" in a.heads:
        S = every_step(sets[2]); np.savez_compressed(f"/tmp/rallynet/{a.tag}_s{a.seed}_f{f}_steps.npz", **S); at = {(int(t), int(s)): i for i, (t, s) in enumerate(zip(S["target"], S["step"])) if t >= 0}; row = np.cumsum(S["target"] >= 0) - 1
        out.append({m: tuple(x.copy() for x in o) for m, o in out[1].items()})        # a moment outside the steps of its own flight keeps the forecast made without the time
        for m, o in out[2].items():
            for t in np.flatnonzero(o[2]):
                i = at.get((int(t), int(D["read"][m][t, 1])))
                if i is not None:
                    o[0][t], o[1][t] = S["P_timed"][row[i]], S["Q_timed"][row[i]]
    return out


T0 = time.time()


def main():
    ap = argparse.ArgumentParser()
    for k in ("file", "live", "tag"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--heads", nargs="*", default=["flight", "motion"], choices=["flight", "motion", "hit", "outcome"]); ap.add_argument("--memory", type=int, default=0)
    ap.add_argument("--d", type=int, default=64); ap.add_argument("--blocks", type=int, default=2); ap.add_argument("--drop", type=float, default=0.2); ap.add_argument("--aug", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--batch", type=int, default=1500, help="steps in a batch"); ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--pre", type=int, default=0, help="epochs of a first stage that only learns how players and shuttle move"); ap.add_argument("--pre-tag", default="", help="start from the first stage this run saved"); ap.add_argument("--call-drop", type=float, default=0, help="dropout while the call is trained (0 = --drop)"); ap.add_argument("--pre-aug", type=float, default=0.1); ap.add_argument("--end-w", type=float, default=0.2); ap.add_argument("--hit-w", type=float, default=0.2); ap.add_argument("--keep", type=float, default=0.5, help="learning rate of the pretrained part, as a share of the rest")
    ap.add_argument("--far", type=float, default=0.05, help="weight of steps more than half a second before the hit"); ap.add_argument("--threads", type=int, default=1); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--folds", nargs="+", type=int, default=list(range(N_FOLDS))); ap.add_argument("--merge", action="store_true"); ap.add_argument("--bf16", action="store_true")
    a = ap.parse_args(); torch.set_num_threads(a.threads); D, lab = load(a); y, fold = D["y"], D["fold"]
    print(f"{len(y)} targets, {(D['end'] > D['st']).sum()} rallies, {(D['Y'] >= 0).sum()} training steps ({time.time() - T0:.0f}s)", flush=True); bases = {m: f"results/oof/eval/g1/rallynet@{a.tag}_{m}/A_s{a.seed}" for m in LEADS}; bases.update({f"{m}_{n}": f"results/oof/eval/g1/rallynet@{a.tag}_{m}_{n}/A_s{a.seed}" for n in ("untold", "timed")[:1 + ("hit" in a.heads)] for m in LEADS})
    P = {m: np.full((len(y), 18), np.nan) for m in bases}; Q = {m: np.full((len(y), 18, 3), np.nan, np.float32) for m in bases}
    for f in a.folds:
        i = np.flatnonzero(fold == f); o = yo = None
        if not a.merge:
            o, *more = fit(D, f, a)
            for n, o2 in zip(("untold", "timed"), more):
                o.update({f"{m}_{n}": v for m, v in o2.items()})
        for m, b in bases.items():
            os.makedirs(os.path.dirname(b), exist_ok=True)
            if a.merge:
                z = np.load(f"{b}_f{f}.npz"); p, q = z["P"], z["dir_head"]
            else:
                p, q, seen = (v[i] for v in o[m]); prior = np.bincount(y[fold != f], minlength=18) / (fold != f).sum(); p = np.where(seen[:, None], p, prior); q = np.where(seen[:, None, None], q, 1 / 3)
                np.savez_compressed(f"{b}_f{f}.npz", P=p, dir_head=q)
            P[m][i], Q[m][i] = p, q; yo = D["yd"][i]; k = yo >= 0; r = np.arange(len(i))
            print(f"fold {f} {m}: type {-np.log(p[r, y[i]] + 1e-9).mean():.4f}, direction at the true type {-np.log(q[r, y[i]][k, yo[k]] + 1e-9).mean():.4f} ({time.time() - T0:.0f}s)", flush=True)
    if a.merge:
        for m, b in bases.items():
            s = score_g1(P[m], y, fold, None); np.savez_compressed(b + ".npz", P=P[m], dir_head=Q[m], y=y, fold=fold, idx=D["q"].lab_idx.to_numpy(), land_err_m=np.full(len(y), np.nan))
            ledger.append("run", goal="g1", model=f"rallynet@{a.tag}_{m}", split="A", seed=a.seed, overall=s["overall"], per_fold=s["per_fold"], gates=check_gates("g1", s["overall"]), oof=b + ".npz",
                          matches=int(lab.match.nunique()), xhat_file=os.path.basename(a.file), note=f"scripts/eval/rally_next.py {vars(a)}"); print(m, {k: round(v, 4) for k, v in s["overall"].items() if isinstance(v, float)})


if __name__ == "__main__":
    main()
