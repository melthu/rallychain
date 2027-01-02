"""Next call from every frame of the second before the hit (rallychain/flight/frames.py), a small Birdseye-style network.

    python scripts/eval/frame_next.py --file XHAT.csv --move-dir DIR --tag TAG [--early --cut 0.3 --cut-file cut0.3.npz] --folds 0

Same targets, folds and inner early-stop matches as scripts/eval/flight_next.py. Inputs: body and shuttle tokens per
frame, and one token for the rally so far (state at the hit, last flights, the hitter's earlier flights). Trained
straight on the label's shot type and direction. Writes P (18 types) and dir_head (direction given each type) per fold;
--merge scores them. --no-frames keeps only the rally token (what the frames add).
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
from rallychain.flight.frames import ARMS, LEGS, FrameNet, windows  # noqa: E402
from rallychain.flight.model import Norm  # noqa: E402
from rallychain.flight.movement import cutoffs, movement  # noqa: E402
from rallychain.flight.seq import build  # noqa: E402
from rallychain.nn.seq import add_frames  # noqa: E402
from rallychain.splits import N_FOLDS, assert_no_canary, assert_no_test  # noqa: E402
from rallychain.xhat_gap import label_table  # noqa: E402


def load(a):
    x = pd.read_csv(a.file); lab = label_table("A", x.match.unique()); x = x[x.match.isin(set(lab.match))]
    assert_no_test(lab.match); assert_no_canary(lab.match); D = build(lab, x); q, X = D["q"], D["x"]
    cl = C.labels(add_frames(lab)); at = lab.index.get_indexer(q.lab_idx); D["dir"] = np.where(cl["call"][at] >= 0, cl["dir"][at], -1)
    air = None; cut = cutoffs(X, a.cut) if a.early else a.cut; S = D["S"].copy(); mem = D["mem"].copy()
    if a.early:      # as flight_next.py --early: nothing read at or after the cutoff
        z = np.load(a.cut_file); assert float(z["cut"]) == a.cut and (z["frame"] == X.frame.to_numpy()).all(); air = z["feats"]
        *_, now = movement(X, a.move_dir, cut, True); S[:, :4] = now; S[:, 4:8] = np.nan; mem[:, [5, 6, 7, 8, 9, 11]] = np.nan
    cache = f"{a.cache}/{a.tag.split('+')[0]}_{a.cut}_{int(a.early)}_{a.T}_{a.step}.npz"
    if os.path.exists(cache):
        z = np.load(cache); W = [z[k] for k in ("body", "feet", "shuttle")]
    else:
        W = windows(X, a.move_dir, cut, a.T, a.step, air); os.makedirs(a.cache, exist_ok=True); np.savez(cache, body=W[0], feet=W[1], shuttle=W[2])
    hit = q.hit.to_numpy(); ok = hit >= 0; h = np.maximum(hit, 0); F = np.where(D["usable"][:, None], D["F"], np.nan); st = q.start.to_numpy(); n = q.n_hist.to_numpy()
    row = [np.where(ok[:, None], A[h], np.nan) for A in (S, mem) + ((air,) if a.early else ())]
    for j in range(1, 5):      # a missed target's last flight runs past the hit, and an early forecast has not seen the incoming one
        k = np.where(ok, hit - j, st + n - j); has = (k >= st) & (k >= 0) & ~((j == 1) & (~ok | a.early)); row.append(np.where(has[:, None], F[np.maximum(k, 0)], np.nan))
    row.append(np.c_[(X.side.to_numpy()[h] == "far") * 1.0]); D["row"] = np.concatenate(row, 1)
    body, feet, sh = (w[h] for w in W)
    for w in (body, feet, sh):
        w[~ok] = np.nan
    N, T = body.shape[:2]; tok = []
    for p in (0, 1):
        tok += [body[:, :, p][:, :, ARMS].reshape(N, T, -1), np.concatenate([body[:, :, p][:, :, LEGS].reshape(N, T, -1), feet[:, :, p]], 2)]
    D["tok"] = tok + [sh]; return D, lab


def fit(D, f, a):
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); fold = D["fold"]; tr, te = fold != f, fold == f
    es = np.isin(D["match"], list(_inner_es(D["match"][tr], f))) & tr; fi = np.flatnonzero(tr & ~es); ei, ti = np.flatnonzero(es), np.flatnonzero(te)
    R = torch.from_numpy(Norm(D["row"][fi])(D["row"])); tok = []
    for t in D["tok"]:
        nm = Norm(t[fi][::3].reshape(-1, t.shape[2])); tok.append(torch.from_numpy(np.clip(nm(t.reshape(-1, t.shape[2])), -4, 4).reshape(t.shape[0], t.shape[1], -1)) * (0 if a.no_frames else 1))
    y, yd = torch.tensor(D["y"]), torch.tensor(D["dir"]); net = FrameNet([t.shape[2] for t in tok], R.shape[1], a.T, a.d, a.blocks, drop=a.drop)
    steps = len(fi) // a.batch; opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.05)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 300) * max(0.03, 0.5 * (1 + np.cos(np.pi * min(1, s / (steps * a.epochs))))))

    def run(i, every=False):
        z = [t[i] for t in tok]
        if a.aug and net.training:   # hide whole frames and whole tokens at random, blur the joints a little
            keep = (torch.rand(len(i), a.T, 1) > a.aug).float(); z = [(t + 0.5 * a.aug * torch.randn_like(t)) * keep * (torch.rand(len(i), 1, 1) > a.aug).float() for t in z]
        h = net(z, R[i]); lt = net.out_type(h)
        if every:
            return lt.softmax(-1), torch.stack([net.direction(h, torch.full((len(i),), k)).softmax(-1) for k in range(18)], 1)
        o = yd[i] >= 0; return Fn.cross_entropy(lt, y[i]), Fn.cross_entropy(net.direction(h[o], y[i][o]), yd[i][o])
    best, bad = 1e9, 0
    for ep in range(a.epochs):
        net.train(); pm = rng.permutation(fi)
        for b in range(steps):
            i = torch.from_numpy(pm[b * a.batch:(b + 1) * a.batch]); lt, ld = run(i); opt.zero_grad(); (lt + ld).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
        net.eval()
        with torch.no_grad():
            v = np.mean([[float(z) for z in run(torch.from_numpy(c))] for c in np.array_split(ei, len(ei) // 1000 + 1)], 0)
        print(f"   ep {ep} inner type {v[0]:.4f} direction {v[1]:.4f} ({time.time() - T0:.0f}s)", flush=True)
        if v.sum() < best - 1e-4:
            best, bad, state = v.sum(), 0, {k: w.clone() for k, w in net.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
    net.load_state_dict(state); net.eval()
    with torch.no_grad():
        P, Q = zip(*[run(torch.from_numpy(c), True) for c in np.array_split(ti, len(ti) // 1000 + 1)])
    return ti, torch.cat(P).numpy(), torch.cat(Q).numpy()


T0 = time.time()


def main():
    ap = argparse.ArgumentParser()
    for k in ("file", "move-dir", "tag"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--cut", type=float, default=0.1); ap.add_argument("--early", action="store_true"); ap.add_argument("--cut-file")
    ap.add_argument("--T", type=int, default=16, help="frames"); ap.add_argument("--step", type=int, default=2, help="label frames between them")
    ap.add_argument("--d", type=int, default=96); ap.add_argument("--blocks", type=int, default=3); ap.add_argument("--drop", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--batch", type=int, default=128); ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--patience", type=int, default=4); ap.add_argument("--threads", type=int, default=1); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folds", nargs="+", type=int, default=list(range(N_FOLDS))); ap.add_argument("--aug", type=float, default=0.0, help="share of frames and of tokens hidden in training")
    ap.add_argument("--no-frames", action="store_true")
    ap.add_argument("--cache", default="/tmp/frames"); ap.add_argument("--merge", action="store_true"); ap.add_argument("--build", action="store_true", help="only write the frame cache")
    a = ap.parse_args(); torch.set_num_threads(a.threads); D, lab = load(a); y, fold = D["y"], D["fold"]
    t = D["tok"]; print(f"{len(y)} targets, seen: " + ", ".join(f"{n} {np.isfinite(k).all(2).mean():.2f}" for n, k in zip(("hitter arms", "legs", "opponent arms", "legs", "shuttle"), t)), flush=True)
    if a.build:
        return
    base = f"results/oof/eval/g1/framenet@{a.tag}/A_s{a.seed}"; os.makedirs(os.path.dirname(base), exist_ok=True)
    P = np.full((len(y), 18), np.nan); Q = np.full((len(y), 18, 3), np.nan, np.float32)
    for f in a.folds:
        if a.merge:
            z = np.load(f"{base}_f{f}.npz"); i, p, q = np.flatnonzero(fold == f), z["P"], z["dir_head"]
        else:
            i, p, q = fit(D, f, a); np.savez_compressed(f"{base}_f{f}.npz", P=p, dir_head=q)
        P[i], Q[i] = p, q; yd = D["dir"][i]; o = yd >= 0
        print(f"fold {f}: type {-np.log(p[np.arange(len(i)), y[i]]).mean():.4f}, direction at the true type {-np.log(q[np.arange(len(i)), y[i]][o, yd[o]]).mean():.4f} ({time.time() - T0:.0f}s)", flush=True)
    if a.merge:
        s = score_g1(P, y, fold, None)
        np.savez_compressed(base + ".npz", P=P, dir_head=Q, y=y, fold=fold, idx=D["q"].lab_idx.to_numpy(), land_err_m=np.full(len(y), np.nan))
        ledger.append("run", goal="g1", model=f"framenet@{a.tag}", split="A", seed=a.seed, overall=s["overall"], per_fold=s["per_fold"], gates=check_gates("g1", s["overall"]),
                      oof=base + ".npz", matches=int(lab.match.nunique()), xhat_file=os.path.basename(a.file), note=f"scripts/eval/frame_next.py {vars(a)}")
        print({k: round(v, 4) for k, v in s["overall"].items() if isinstance(v, float)})


if __name__ == "__main__":
    main()
