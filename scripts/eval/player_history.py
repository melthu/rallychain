"""Next call from video, corrected by how each player has played earlier in the match.

    python scripts/eval/player_history.py --file XHAT.csv --base calls_video@TAG_hit --name calls_video_ph@TAG_hit [--early]

After every rally, each player gets an offset on the log odds of the 18 types and one on the three directions, fitted on
their own shots in the EARLIER rallies of the match: what perception read them play against what the base mix expected.
Ridge penalty, older rallies count less (half-life 40 rallies). No ShuttleSet label of the scored match is used: the read
type and direction become a probability over the true ones with a confusion table counted on the other folds, so that a
systematic misreading by perception does not look like a habit. Penalties are picked on the other folds. Who hits next:
perception's hitter at the hit; with --early, or for a hit perception missed, the player who did not hit last.
--false-hits also learns from hits that match no scored ShuttleSet stroke, with the base forecast of the nearest target.
Only strokes ShuttleSet has get a base forecast, so this is the test of what such extra hits do.
"""
import argparse
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd
from scipy.special import logsumexp

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.dirname(os.path.abspath(__file__))]
os.chdir(ROOT)
from call_pool import by_match  # noqa: E402
from rallychain import calls as C  # noqa: E402
from rallychain.data import SHOT_TYPES  # noqa: E402
from rallychain.eval import ledger  # noqa: E402
from rallychain.eval.scorers import _g1, score_g1call  # noqa: E402
from rallychain.flight import seq  # noqa: E402
from rallychain.nn.seq import add_frames  # noqa: E402
from rallychain.splits import N_FOLDS, assert_no_canary, assert_no_test  # noqa: E402
from rallychain.xhat_gap import label_table  # noqa: E402

U, W, HALF = 330 / 6.7, 5.18 / 6, 40.0       # court units per metre, half a singles lane, rallies
GRID = dict(type=(5.0, 10.0, 30.0), dir=(15.0, 30.0, 80.0)); JOB = {}


def norm(L):
    return L - logsumexp(L, -1, keepdims=True)


def read_calls(h):
    """Type and direction of every hit as perception read them (-1 = not known)."""
    ty = h.type.map({s: i for i, s in enumerate(SHOT_TYPES)}).fillna(-1).astype(int).to_numpy(); ty = np.where(ty < C.N_TYPES, ty, -1)
    s = np.where(h.side == "far", -1.0, 1.0); u0 = s * (np.where(h.f3_x0.notna(), h.f3_x0, (h.hit_cx - 25) / U) - 3.05); u1 = s * ((h.landing_cx - 25) / U - 3.05)
    lane = lambda u: np.where(u < -W, 0, np.where(u > W, 2, 1))  # noqa: E731
    d = C.direction(lane(u0), lane(u1)); serve = np.isin(ty, [i for i, t in enumerate(SHOT_TYPES) if "service" in t])
    d = np.where(serve, np.where(abs(u1) < W, 0, np.where(abs(u1) < 2 * W, 1, 2)), d)
    return ty, np.where(np.isfinite(u0) & np.isfinite(u1), d, -1)


def true_given_read(L, read, y, fold, known):
    """P(true class | what was read, forecast) per row; the confusion table comes from the other folds."""
    K = L.shape[1]; R = np.zeros_like(L); ok = (read >= 0) & known
    for f in range(N_FOLDS):
        m = ok & (fold != f); c = np.full((K, K), 0.5); np.add.at(c, (y[m], read[m]), 1); c /= c.sum(1, keepdims=True)
        i = (fold == f) & (read >= 0); p = np.exp(L[i]) * c[:, read[i]].T; R[i] = p / p.sum(1, keepdims=True)
    return R


def newton(L, R, w, lam, z):
    """argmin_z of the weighted cross entropy of softmax(L + z) to R + lam / 2 |z|^2."""
    for _ in range(4):
        Z = L + z; P = np.exp(Z - Z.max(1, keepdims=True)); P /= P.sum(1, keepdims=True); wp = w[:, None] * P
        s = np.linalg.solve(np.diag(wp.sum(0)) - wp.T @ P + lam * np.eye(len(z)), (wp - w[:, None] * R).sum(0) + lam * z); z = z - s
        if np.abs(s).max() < 1e-3:
            break
    return z


def offsets(key):
    kind, lam = key; L, R, use = JOB[kind]; q = JOB["rows"]; r = q.rally.to_numpy(); off = np.zeros_like(L)
    for (_, who), g in q.groupby(["match", "who"]):
        if who == "":                         # nobody known yet
            continue
        ix = g.index.to_numpy(); z = np.zeros(L.shape[1])
        for rr in np.unique(r[ix]):
            e = ix[(r[ix] < rr) & use[ix]]
            if len(e):
                z = newton(L[e], R[e], 0.5 ** ((rr - r[e]) / HALF), lam, z); off[ix[r[ix] == rr]] = z
    return key, off


def main():
    ap = argparse.ArgumentParser()
    for k in ("file", "base", "name"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--early", action="store_true"); ap.add_argument("--false-hits", action="store_true"); ap.add_argument("--no-save", action="store_true"); ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args(); x = pd.read_csv(a.file); assert_no_test(x.match); assert_no_canary(x.match); lab = label_table("A", x.match.unique())
    h = x.assign(rally_id=x.match + "_" + x.set.astype(str) + "_" + x.rally.astype(str)).sort_values(["match", "set", "rally", "frame"], kind="stable").reset_index(drop=True)
    order = lab.groupby("match").rally_id.transform(lambda s: pd.factorize(s)[0]); rally_no = dict(zip(lab.rally_id, order))
    q = seq.queries(lab, h).set_index("lab_idx"); t = lab[lab.is_target]; q = q.loc[t.index]; hit = q.hit.to_numpy(); n = len(t); i = np.arange(n)
    L = C.labels(add_frames(lab)); at = lab.is_target.to_numpy(); yc, yd = L["call"][at], L["dir"][at]; y, fold, match = t.y.to_numpy(), t.fold.to_numpy(), t.match.to_numpy(); ok = yc >= 0
    names = h.hitter.astype(str).to_numpy(); pair = {m: sorted(g.unique()) for m, g in h.assign(hitter=names).groupby("match").hitter}
    before = np.where(q.n_hist > 0, q.start + q.n_hist - 1, -1); last = np.where(before >= 0, names[np.maximum(before, 0)], "")
    other = np.array([next((p for p in pair[m] if p != w), "") if w else "" for m, w in zip(match, last)], object)
    who = other if a.early else np.where(hit >= 0, names[np.maximum(hit, 0)], other)
    zb = np.load(f"results/oof/eval/g1call/{a.base}/A_s0.npz"); o = pd.Series(np.arange(len(zb["idx"])), index=zb["idx"]).loc[t.index].to_numpy()
    lt, ld = (np.log(np.clip(zb[k][o].astype(float), 1e-9, 1)) for k in ("P_type", "P_dir")); ty, dr = read_calls(h); ot, od = (np.where(hit >= 0, v[np.maximum(hit, 0)], -1) for v in (ty, dr))
    rows = pd.DataFrame(dict(match=match, who=who, rally=t.rally_id.map(rally_no).to_numpy())); seen = np.where(hit >= 0, names[np.maximum(hit, 0)], ""); near = i
    # what a player did counts for the player perception saw hit; who is asked about is `who`: evidence rows are kept apart
    ev = pd.DataFrame(dict(match=match, who=seen, rally=rows.rally)); extra = np.zeros(0, int)
    if a.false_hits:
        start = h.groupby("rally_id").cumcount().to_numpy() == 0; f = pd.DataFrame(dict(h=np.arange(len(h)), rally_id=h.rally_id, frame=h.frame))[~np.isin(np.arange(len(h)), hit) & ~start & (ty >= 0)]
        T = {k: (g.index.to_numpy(), g.frame_num.to_numpy(float)) for k, g in t.reset_index(drop=True).groupby("rally_id")}; f = f[f.rally_id.isin(T.keys())]
        near = np.r_[i, [T[k][0][np.argmin(abs(T[k][1] - v))] for k, v in zip(f.rally_id, f.frame)]].astype(int); extra = f.h.to_numpy()
        ev = pd.concat([ev, pd.DataFrame(dict(match=h.match[extra].to_numpy(), who=names[extra], rally=f.rally_id.map(rally_no).to_numpy()))], ignore_index=True)
    et, ed = np.r_[ot, ty[extra]], np.r_[od, dr[extra]]; lte = lt[near]; lde = ld[near, np.clip(et, 0, C.N_TYPES - 1)]; true = np.arange(len(near)) < n
    Rt = true_given_read(lte, et, y[near], fold[near], true); Rd = true_given_read(lde, ed, yd[near], fold[near], true & ok[near])
    JOB.update(rows=pd.concat([rows, ev], ignore_index=True), type=(np.r_[lt, lte], np.r_[lt, Rt], np.r_[np.zeros(n, bool), et >= 0]),
               dir=(np.r_[lde[:n], lde], np.r_[lde[:n], Rd], np.r_[np.zeros(n, bool), (et >= 0) & (ed >= 0)]))
    with mp.get_context("fork").Pool(a.procs) as p:
        off = {k: v[:n] for k, v in p.map(offsets, [(k, lam) for k in GRID for lam in GRID[k]], chunksize=1)}

    def calls(dt, dd):
        P = C.calls_from_dir(np.exp(norm(lt + dt)), np.exp(norm(ld + dd[:, None]))); return P / P.sum(1, keepdims=True)
    nl = lambda P: -np.log(P[i, np.maximum(yc, 0)])  # noqa: E731
    best = {k: np.zeros_like(v) for k, v in (("type", lt), ("dir", ld[:, 0]))}; pick = {}
    for k in GRID:
        N = [nl(calls(off[k, lam], 0 * best["dir"]) if k == "type" else calls(0 * lt, off[k, lam])) for lam in GRID[k]]; pick[k] = []
        for f in range(N_FOLDS):
            j = int(np.argmin([v[ok & (fold != f)].mean() for v in N])); pick[k].append(GRID[k][j]); best[k][fold == f] = off[k, GRID[k][j]][fold == f]
    P = calls(best["type"], best["dir"]); s = score_g1call(P, yc, fold); pt = np.exp(norm(lt + best["type"])); g = _g1(pt, y); b = nl(calls(0 * lt, 0 * best["dir"])); v = nl(P)
    print(a.name, " ".join(f"{k} {w:.4f}" for k, w in s["overall"].items() if isinstance(w, float)), "| 18 types nll", round(g["nll"], 4)); print("   folds", np.round(s["per_fold"]["nll"], 4).tolist(), "penalties", pick, "extra hits", len(extra))
    print(f"   vs {a.base} ({b[ok].mean():.4f}):", by_match((v - b)[ok], match[ok]))
    if not a.no_save:
        p = f"results/oof/eval/g1call/{a.name}/A_s0.npz"; os.makedirs(os.path.dirname(p), exist_ok=True)
        np.savez_compressed(p, idx=t.index.to_numpy(), y=yc, fold=fold, P=P.astype(np.float32), P_type=pt.astype(np.float32), P_dir=np.exp(norm(ld + best["dir"][:, None])).astype(np.float32))
        ledger.append("run", goal="g1call", model=a.name, split="A", seed=0, overall=s["overall"], per_fold=s["per_fold"], gates=[], oof=p, matches=int(t.match.nunique()), xhat_file=os.path.basename(a.file),
                      types18={k: w for k, w in g.items() if isinstance(w, float)}, weights=pick, note=f"video call + player history, scripts/eval/player_history.py base={a.base} false_hits={a.false_hits}")


if __name__ == "__main__":
    main()
