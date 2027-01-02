"""Next shot as a 3D flight: train on flights, score as shot names (rallychain/flight).

    python scripts/eval/flight_next.py --file /path/xhat_wxtfc_69_A0.csv --tag wxtfc_69 --split A --seed 0

Same matches, folds and target strokes as scripts/eval/xhat_gap.py. Per fold: fit the flight model (log loss of the
real flight), fit the naming model on real flights, sample --samples flights per target, name each, average. Every
early stop uses inner matches of the training folds (rallychain.eval.models._inner_es). Writes OOF
results/oof/eval/g1/<model>/<split>_s<seed>.npz (P, y, fold, land_err_m, idx as xhat_gap, plus flight diagnostics).
The launch is predicted as bins (elevation, then speed, then direction); --bins 0 gives the mixture of --k flights.
Arms: --direct trains the same transformer on shot names straight away (no flights in the output).
"""
import argparse
import json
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
from rallychain.flight.model import FlightNet, Namer, Norm  # noqa: E402
from rallychain.flight.movement import cutoffs, movement  # noqa: E402
from rallychain.flight.seq import FLIGHT, STATE, build, flight_vec, simulate  # noqa: E402
from rallychain.nn.seq import add_frames  # noqa: E402
from rallychain.splits import N_FOLDS, assert_no_canary, assert_no_test  # noqa: E402
from rallychain.xhat_gap import label_table  # noqa: E402

LANE_M = 49.18 / 150    # metres sideways -> the units of rallychain/calls.py lanes


def sequences(D):
    """One sequence per rally (all matched targets) + one per missed target. Each: hit rows, blank-last-flight flag,
    target rows (into q) and their positions."""
    q = D["q"]; out = []
    x_n = D["x"].groupby("rally_id", sort=False).size()
    m = q[q.hit >= 0]
    for rid, g in m.groupby("rally_id", sort=False):
        st = g.start.iat[0]; n = min(x_n[rid], int(g.n_hist.max()) + 1)
        out.append((np.arange(st, st + n), False, g.index.to_numpy(), g.n_hist.to_numpy()))
    for r in q[q.hit < 0].itertuples():
        h = np.arange(r.start, r.start + r.n_hist) if r.start >= 0 else np.array([], int)
        out.append((np.r_[h, -1].astype(int), True, np.array([r.Index]), np.array([len(h)])))
    return out


def batches(seqs, size, rng=None):
    """Batches of about `size` hits, similar lengths together."""
    L = np.array([len(s[0]) for s in seqs])
    o = np.argsort(L + (rng.random(len(L)) * 3 if rng is not None else 0), kind="stable"); out, cur = [], []
    for i in o:
        if cur and (len(cur) + 1) * L[i] > size:
            out.append(cur); cur = []
        cur.append(i)
    out.append(cur)
    if rng is not None:
        rng.shuffle(out)
    return out


def collate(seqs, ids, S, F, blankS, blankF):
    T = max(len(seqs[i][0]) for i in ids)
    BS = np.zeros((len(ids), T, S.shape[1]), np.float32); BF = np.zeros((len(ids), T, F.shape[1]), np.float32)
    b, p, t = [], [], []
    for r, i in enumerate(ids):
        rows, miss, tq, tp = seqs[i]; n = len(rows)
        BS[r, :n] = S[rows]; BF[r, :n] = F[rows]
        if miss:
            BS[r, n - 1] = blankS[int(n == 1)]; BF[r, n - 1] = blankF
            if n > 1:
                BF[r, n - 2] = blankF       # that flight's fit runs past the missed hit
        b += [r] * len(tq); p += list(tp); t += list(tq)
    return torch.from_numpy(BS), torch.from_numpy(BF), torch.tensor(b), torch.tensor(p), np.array(t)


def fit_flight(D, seqs, tr, es, a, seed):
    """Returns predict(seq ids) -> (target rows, mixture or type logits, lost logits)."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    q, u = D["q"], D["usable"]; hit = q.hit.to_numpy()
    good = (hit >= 0) & u[np.maximum(hit, 0)]
    trh = D["x"].match.isin(set(D["match"][tr])).to_numpy()
    ns, nf = Norm(D["S"][trh]), Norm(D["F"][trh & u])
    A = nf.z(np.concatenate([D["S"][:, [6, 7, 5]], np.zeros((len(D["S"]), 3))], 1))[:, :3]   # incoming flight's end
    A = np.nan_to_num(np.clip(A, -3, 3)) * (np.arange(len(A)) > D["start"])[:, None]
    A = (0 if a.early else 1) * torch.from_numpy(np.where((hit >= 0)[:, None], A[np.maximum(hit, 0)], 0).astype(np.float32))
    S = ns(D["S"]); F = np.concatenate([nf(np.where(u[:, None], D["F"], np.nan)), (~u)[:, None].astype(np.float32)], 1)
    if a.lags:
        k = np.arange(len(S)); lag = []
        for j in range(1, a.lags + 1):
            ok = (k - j >= D["start"]) & (not a.early or j > 1); lag.append(np.where(ok[:, None], F[np.maximum(k - j, 0)], 0))
        S = np.concatenate([S] + lag, 1).astype(np.float32)
    if a.mem:
        S = np.concatenate([S, Norm(D["mem"][trh])(D["mem"])], 1)
    if "air" in D:
        S = np.concatenate([S, Norm(D["air"][trh])(D["air"])], 1)
    if "mv" in D and a.move != "none":
        S = np.concatenate([S, np.clip(Norm(D["mv"][trh])(D["mv"]), -4, 4)], 1)
    blank = np.full((2, len(STATE)), np.nan); blank[:, 9] = [0, 1]
    bS = np.pad(ns(blank), ((0, 0), (0, S.shape[1] - 2 * len(STATE)))); bF = np.r_[nf(np.full((1, 6), np.nan))[0], 1].astype(np.float32)
    Y = torch.from_numpy(np.nan_to_num(np.clip(nf.z(D["F"]), -8, 8))[np.maximum(hit, 0)].astype(np.float32))
    y = torch.tensor(D["y"]); g = torch.from_numpy(good); yd = torch.tensor(D["dir"])
    net = FlightNet(S.shape[1], F.shape[1], k=a.k, d=a.d, layers=a.layers, drop=a.drop, direct=a.direct, bins=a.bins, sig_min=a.sig, early=a.early, type_first=a.type_first)
    if a.bins:
        net.set_bins(Y[torch.from_numpy(good & tr & ~es)][:, 3:])
    seq_m = np.array([D["match"][s[2][0]] for s in seqs])
    sfit = [s for s, m in zip(seqs, seq_m) if m in tr_set(D, tr & ~es)]; ses = [s for s, m in zip(seqs, seq_m) if m in tr_set(D, es)]
    steps = len(batches(sfit, a.batch, rng)); opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.02)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 200) * max(0.05, 1 - s / (steps * a.epochs)))

    def losses(sq, ids):
        BS, BF, b, p, t = collate(sq, ids, S, F, bS, bF)
        h = net.encode(BS, BF)[b, p]
        if a.direct:
            l = Fn.cross_entropy(net.out_type(h), y[t]); return l, l.detach(), len(t)
        gt = g[t]; lc, ll = net.logp(net.given(h[gt], y[t][gt]), A[t][gt], Y[t][gt]) if gt.any() else (torch.zeros(1), torch.zeros(1))
        o = net.lost(h.detach()); aux = Fn.binary_cross_entropy_with_logits(o[:, 0], (~gt).float())
        if (~gt).any():
            aux = aux + Fn.cross_entropy(o[~gt, 1:], y[t][~gt])
        if a.name_w:   # shot names also shape the rally vector
            aux = aux + a.name_w * Fn.cross_entropy(net.out_type(h), y[t])
        if a.dir_w and (yd[t] >= 0).any():   # direction of the call given the shot type; known landings only
            o = yd[t] >= 0; aux = aux + a.dir_w * Fn.cross_entropy(net.direction(h[o], y[t][o]), yd[t][o])
        if a.probe:   # diagnostic: how much shot-name information the flight model's own vector carries
            aux = aux + Fn.cross_entropy(net.probe(h.detach()), y[t])
        return -a.wc * lc.mean() - ll.mean() + aux, (-ll.mean() * (0.3 if a.type_first else 1) + (Fn.cross_entropy(net.out_type(h), y[t]) if a.type_first else 0)).detach(), int(gt.sum())

    best, state, bad = 1e9, None, 0; es_b = batches(ses, 4000)
    for ep in range(a.epochs):
        net.train()
        for ids in batches(sfit, a.batch, rng):
            l, _, _ = losses(sfit, ids); opt.zero_grad(); l.backward()
            nn_clip = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()  # noqa: F841
        net.eval()
        with torch.no_grad():
            r = [losses(ses, ids) for ids in es_b]
        v = sum(float(x[1]) * x[2] for x in r) / sum(x[2] for x in r)
        if a.verbose:
            print(f"   ep {ep} inner {v:.4f}", flush=True)
        if v < best - 1e-4:
            best, state, bad = v, {k: w.clone() for k, w in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= a.patience:
                break
    net.load_state_dict(state); net.eval()

    def predict(sq):
        rows, mix, lost, lp, pr, tp, dr = [], [], [], [], [], [], []
        with torch.no_grad():
            for ids in batches(sq, 4000):
                BS, BF, b, p, t = collate(sq, ids, S, F, bS, bF); h = net.encode(BS, BF)[b, p]; rows.append(t)
                if a.direct:
                    mix.append(net.out_type(h).softmax(-1)); continue
                mix.append(net.sample(h, A[t], a.samples, seed * 1000 + len(mix))); lost.append(net.lost(h)); pr.append(net.probe(h).log_softmax(-1)[torch.arange(len(t)), y[t]]); lp.append(sum(net.logp(net.given(h, y[t]), A[t], Y[t]))); tp.append(net.out_type(h).softmax(-1))
                dr.append(torch.stack([net.direction(h, torch.full((len(t),), k)).softmax(-1) for k in range(18)], 1))
        rows = np.concatenate(rows)
        if a.direct:
            return rows, torch.cat(mix).numpy(), None, None, None, None
        if a.probe:
            print(f"   probe nll {-torch.cat(pr).mean():.4f}", flush=True)
        return rows, torch.cat(mix).numpy(), torch.cat(lost), torch.cat(lp).numpy(), torch.cat(tp).numpy(), torch.cat(dr).numpy()
    return predict, nf, ns, best, ep


def tr_set(D, m):
    return set(D["match"][m])


def fit_namer(D, inp, good, tr, es, seed, a):
    """inp(rows, flights) -> features. Trained on real flights of the training folds, labels = ShuttleSet types."""
    torch.manual_seed(seed + 7); hit = D["q"].hit.to_numpy()
    f = np.flatnonzero(tr & ~es & good); v = np.flatnonzero(es & good)
    X = {k: torch.from_numpy(inp(r, D["F"][hit[r]])) for k, r in (("f", f), ("v", v))}
    y = torch.tensor(D["y"]); L = torch.from_numpy(D["land"].astype(np.float32)); okL = torch.isfinite(L).all(1)
    net = Namer(X["f"].shape[1]); opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=0.02)

    def loss(xb, r):
        lt, ld = net(xb); o = okL[r]
        return Fn.cross_entropy(lt, y[r]), (ld[o] - L[r][o]).abs().mean()
    best, bad = 1e9, 0
    for ep in range(60):
        net.train(); pm = torch.randperm(len(f))
        for i in range(0, len(f), 512):
            b = pm[i:i + 512]; ce, l1 = loss(X["f"][b], f[b.numpy()]); opt.zero_grad(); (ce + 0.3 * l1).backward(); opt.step()
        net.eval()
        with torch.no_grad():
            ce, l1 = loss(X["v"], v)
        if float(ce) < best - 1e-4:
            best, bad, st = float(ce), 0, {k: w.clone() for k, w in net.state_dict().items()}
        else:
            bad += 1
            if bad == 3:
                for gr in opt.param_groups:
                    gr["lr"] /= 4
            if bad >= 6:
                break
    net.load_state_dict(st); net.eval(); return net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--split", default="A"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folds", nargs="+", type=int, default=list(range(N_FOLDS)))
    ap.add_argument("--samples", type=int, default=100); ap.add_argument("--k", type=int, default=8, help="mixture components, used when --bins 0")
    ap.add_argument("--d", type=int, default=144); ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--drop", type=float, default=0.2); ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--batch", type=int, default=300, help="hits per batch"); ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--patience", type=int, default=8); ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--mem", action="store_true", help="add the hitter's flights in earlier rallies of this match")
    ap.add_argument("--name-w", type=float, default=0.0, help="weight of a shot-name loss on the rally vector (0 = none)")
    ap.add_argument("--dir-w", type=float, default=0.0, help="weight of the loss of the call's direction given the shot type (0 = none)")
    ap.add_argument("--move", choices=["none", "feet", "pose"], help="add the last half second of movement before each hit")
    ap.add_argument("--move-dir"); ap.add_argument("--move-cut", type=float, default=0.0, help="stop this many seconds before the hit")
    ap.add_argument("--early", action="store_true", help="true forecast --move-cut seconds before the hit: also drops the "
                    "flight still in the air, contact point, hit time and feet after the cutoff")
    ap.add_argument("--cut-file", help="with --early: scripts/eval/cut_refit.py output for the same cutoff")
    ap.add_argument("--type-first", action="store_true", help="P(type) x P(flight | type); needs --name-w. Shot names come from the type head")
    ap.add_argument("--head-avg", action="store_true", help="shot names = average of the named flights and the type head (needs --name-w)")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--bins", type=int, default=24, help="launch as bins per number, one after the other, instead of a mixture")
    ap.add_argument("--sig", type=float, default=0.05, help="narrowest spread of a mixture component, in sd")
    ap.add_argument("--wc", type=float, default=0.3, help="training weight of the contact-point part")
    ap.add_argument("--lags", type=int, default=2, help="past flights copied into the state token")
    ap.add_argument("--direct", action="store_true"); ap.add_argument("--name", default=None)
    ap.add_argument("--merge", action="store_true", help="score fold files written by earlier --folds runs")
    ap.add_argument("--verbose", action="store_true"); ap.add_argument("--no-ledger", action="store_true")
    a = ap.parse_args(); torch.set_num_threads(a.threads); t0 = time.time()
    x = pd.read_csv(a.file); lab = label_table(a.split, x.match.unique())
    x = x[x.match.isin(set(lab.match))]; assert_no_test(lab.match); assert_no_canary(lab.match)
    D = build(lab, x); q, y, fold = D["q"], D["y"], D["fold"]
    assert not a.early or a.move
    if a.move:
        ft, ps, now = movement(D["x"], a.move_dir, cutoffs(D["x"], a.move_cut) if a.early else a.move_cut, True)
        if a.early:      # everything read at or after the cutoff goes: feet are those at the cutoff, the rest is blanked
            D["S"][:, :4] = now; D["S"][:, 4:8] = np.nan
            D["mem"][:, [5, 6, 7, 8, 9, 11]] = np.nan      # these look up the contact point's depth and height
            if a.cut_file:
                z = np.load(a.cut_file); assert float(z["cut"]) == a.move_cut and (z["frame"] == D["x"].frame.to_numpy()).all(); D["air"] = z["feats"]
        D["mv"] = ft if a.move == "feet" else np.concatenate([ft, ps], 1)
        print(f"movement seen: feet {np.isfinite(ft).mean():.3f}, joints {np.isfinite(ps).mean():.3f}", flush=True)
    cl = C.labels(add_frames(lab)); at = lab.index.get_indexer(q.lab_idx); D["dir"] = np.where(cl["call"][at] >= 0, cl["dir"][at], -1)
    PD = {k: np.full((len(q), 18, 3), np.nan, np.float32) for k in ("dir_head", "dir_flight")}
    hit = q.hit.to_numpy()
    good = (hit >= 0) & D["usable"][np.maximum(hit, 0)]; seqs = sequences(D)
    assert sorted(np.concatenate([s[2] for s in seqs])) == list(range(len(q)))
    sfold = np.array([fold[s[2][0]] for s in seqs]); n = len(q)
    print(f"{n} targets, {(hit < 0).sum()} missed, {good.mean():.3f} with a readable flight ({time.time() - t0:.0f}s)", flush=True)
    P = np.full((n, 18), np.nan); R = {k: np.full(n, np.nan) for k in ("land_err", "flight_nll", "p_lost", "netz_err", "floor_err", "name_nll")}
    for f in () if a.merge else a.folds:
        t1 = time.time(); tr, te = fold != f, fold == f
        es = np.isin(D["match"], list(_inner_es(D["match"][tr], f))) & tr
        predict, nf, ns, best, ep = fit_flight(D, seqs, tr, es, a, a.seed)
        rows, samp, lost, lp, head, dhead = predict([s for s, sf in zip(seqs, sfold) if sf == f])
        if a.direct:
            P[rows] = samp; print(f"fold {f}: nll {-np.log(P[rows, y[rows]]).mean():.4f} inner {best:.4f} ep {ep} ({time.time() - t1:.0f}s)", flush=True); continue
        Sq = ns(np.where((hit >= 0)[:, None], D["S"][np.maximum(hit, 0)], np.nan))
        prev = np.where((hit >= 0) & (q.n_hist > 0) & (not a.early), hit - 1, -1)
        Fp = nf(np.where(((prev >= 0) & D["usable"][prev])[:, None], D["F"][prev], np.nan))

        if "air" in D:
            trh = D["x"].match.isin(set(D["match"][tr])).to_numpy()
            Fp = Norm(D["air"][trh])(np.where((hit >= 0)[:, None], D["air"][np.maximum(hit, 0)], np.nan))

        def inp(r, fl):
            return np.concatenate([nf(fl), Sq[r], Fp[r]], 1)
        namer = fit_namer(D, inp, good, tr, es, a.seed, a)
        fl = samp * nf.s + nf.m; N = len(rows)
        with torch.no_grad():
            pt, ld, dq = [], [], []
            for i in range(0, N, 2000):
                r = np.repeat(rows[i:i + 2000], a.samples)
                lt, l2 = namer(torch.from_numpy(inp(r, fl[i:i + 2000].reshape(-1, 6))))
                w = lt.softmax(-1).reshape(-1, a.samples, 18); pt.append(w.mean(1))
                # direction of each sampled flight: lane it is hit from, lane it is named to land in
                k = C.direction(C.lane(fl[i:i + 2000, :, 0].reshape(-1) * LANE_M), C.lane(l2[:, 0].numpy() * LANE_M))
                e = Fn.one_hot(torch.from_numpy(k), 3).float().reshape(-1, a.samples, 3); dq.append(torch.einsum("nst,nsd->ntd", w, e) + 0.5 * e.mean(1, keepdim=True) + 0.02)
                ld.append(l2.reshape(-1, a.samples, 2).median(1).values)
            pt, ld, dq = torch.cat(pt).numpy(), torch.cat(ld).numpy(), torch.cat(dq); PD["dir_flight"][rows] = (dq / dq.sum(-1, keepdim=True)).numpy()
            PD["dir_head"][rows] = dhead
            gr = good[rows]; lt, _ = namer(torch.from_numpy(inp(rows[gr], D["F"][hit[rows[gr]]])))
            R["name_nll"][rows[gr]] = Fn.cross_entropy(lt, torch.from_numpy(y[rows[gr]]), reduction="none").numpy()
        pl = torch.sigmoid(lost[:, 0]).numpy()[:, None]
        P[rows] = (1 - pl) * pt + pl * lost[:, 1:].softmax(-1).numpy()
        nm = lambda Q: -np.log(np.maximum(Q[np.arange(N), y[rows]], 1e-12)).mean()  # noqa: E731
        if a.name_w:
            print(f"fold {f}: named flights {nm(P[rows]):.4f}, type head {nm(head):.4f}, average {nm((P[rows] + head) / 2):.4f}", flush=True)
            if a.type_first:
                P[rows] = head
            elif a.head_avg:
                P[rows] = (P[rows] + head) / 2
        dl = D["dir"][rows]; o = dl >= 0; nd = lambda Q: -np.log(Q[rows[o], y[rows[o]], dl[o]]).mean()  # noqa: E731
        print(f"fold {f}: direction at the true type: head {nd(PD['dir_head']):.4f}, sampled flights {nd(PD['dir_flight']):.4f}", flush=True)
        R["p_lost"][rows] = pl[:, 0]; R["flight_nll"][rows[gr]] = -lp[gr] + np.log(nf.s).sum()
        R["land_err"][rows] = np.hypot(*(ld - D["land"][rows]).T)
        # against the real 3D flight: 20 samples each, median net height and floor point
        gi = rows[gr]; m = min(20, a.samples); X0, V0 = flight_vec(fl[gr][:, :m].reshape(-1, 6)); s = simulate(X0, V0, dt=1 / 60)
        rt = simulate(*flight_vec(D["F"][hit[gi]]), dt=1 / 60)
        with np.errstate(all="ignore"):
            R["netz_err"][gi] = np.abs(np.nanmedian(s["net_z"].reshape(-1, m), 1) - rt["net_z"])
            R["floor_err"][gi] = np.hypot(*(np.nanmedian(s["floor"].reshape(-1, m, 2), 1) - rt["floor"]).T)
        nl = -np.log(np.maximum(P[rows, y[rows]], 1e-12))
        print(f"fold {f}: nll {nl.mean():.4f} (readable {nl[gr].mean():.4f}) flight {np.nanmean(R['flight_nll'][gi]):.3f} "
              f"naming real flights {np.nanmean(R['name_nll'][gi]):.3f} land {np.nanmedian(R['land_err'][rows]):.2f} m "
              f"net {np.nanmedian(R['netz_err'][gi]):.2f} m floor {np.nanmedian(R['floor_err'][gi]):.2f} m inner {best:.4f} ep {ep} ({time.time() - t1:.0f}s)", flush=True)
    model = a.name or ("flightnet_direct" if a.direct else "flightnet") + "@" + a.tag
    base = f"results/oof/eval/g1/{model}/{a.split}_s{a.seed}"; os.makedirs(os.path.dirname(base), exist_ok=True)
    if not a.merge:   # folds can run in separate processes; --merge scores them together
        for f in a.folds:
            np.savez_compressed(f"{base}_f{f}.npz", P=P, **R, **({k: v[fold == f] for k, v in PD.items()} if a.dir_w else {}))
    for f in range(N_FOLDS) if a.merge else ():
        z = np.load(f"{base}_f{f}.npz"); m = fold == f; P[m] = z["P"][m]
        for k in R:
            R[k][m] = z[k][m]
        for k in PD if a.dir_w else ():
            PD[k][m] = z[k]
    done = np.isfinite(P).all(1)
    s = score_g1(P[done], y[done], fold[done], None if a.direct else R["land_err"][done]); o = s["overall"]
    print(model, " ".join(f"{k} {v:.4f}" for k, v in o.items() if isinstance(v, float)), flush=True)
    if a.no_ledger or not done.all():
        return
    oof = base + ".npz"
    np.savez_compressed(oof, P=P, y=y, fold=fold, idx=q.lab_idx.to_numpy(), hit=hit, good=good, land_err_m=R["land_err"], **R, **(PD if a.dir_w else {}))
    ledger.append("run", goal="g1", model=model, split=a.split, seed=a.seed, overall=o, per_fold=s["per_fold"], gates=check_gates("g1", o),
                  oof=oof, secs=round(time.time() - t0), matches=int(lab.match.nunique()), xhat_file=os.path.basename(a.file),
                  extra={k: float(np.nanmean(v) if k in ("flight_nll", "name_nll", "p_lost") else np.nanmedian(v)) for k, v in R.items()} if not a.direct else {},
                  note="next 3D flight, sampled and named; input = 3D rally only (no shot types, players or scores). "
                       + json.dumps({k: v for k, v in vars(a).items() if k in ("k", "bins", "mem", "name_w", "dir_w", "move", "move_cut", "early", "type_first", "head_avg", "lags", "epochs", "d", "layers", "drop", "lr", "samples")}))


if __name__ == "__main__":
    main()
