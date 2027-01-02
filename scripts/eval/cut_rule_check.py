"""Do the next-shot inputs change when everything that is not known yet is taken away or scrambled?

    python scripts/eval/cut_rule_check.py --file XHAT.csv [--rounds 4] [--procs 4]

A shot's flight, landing and type may be used only once the shot is over. Per round one target per match is drawn and
every later stroke is deleted. At the hit, the target's own flight, landing and type are scrambled. 0.3 s before the hit
the same goes for the shot still in the air, and the target stroke keeps only its frame and hitter. Inputs that move are listed.
Frame rate comes from the full file: it is a property of the video.
"""
import argparse
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.dirname(os.path.abspath(__file__))]
os.chdir(ROOT)
from rallychain.data import SHOT_TYPES  # noqa: E402
from rallychain.flight import seq  # noqa: E402
from rallychain.xhat_gap import label_table, xhat_features  # noqa: E402
from xhat_gap import AFTER_CUTOFF, build3d  # noqa: E402

FEET = [f"{p}_location_c{c}" for p in ("player", "opponent") for c in "xy"]


def inputs(lab, x, fps):
    seq.label_rate = lambda t: t.assign(fps=t.match.map(fps))
    X, _ = xhat_features(lab, x, build3d); D = seq.build(lab, x); t = D["q"].hit.to_numpy(); ok = t >= 0; h = t[ok]; out = {}
    X = X.loc[D["q"].lab_idx.to_numpy()[ok]]; E = X.drop(columns=[c for c in X if AFTER_CUTOFF.match(c)])
    F = np.where(D["usable"][:, None], D["F"], np.nan); st = D["start"]
    lag = lambda j: np.where((h - j >= st[h])[:, None], F[np.maximum(h - j, 0)], np.nan)  # noqa: E731
    fl = {f"lag{j} {c}": lag(j)[:, i] for j in (1, 2, 3, 4) for i, c in enumerate(seq.FLIGHT)}; S = {f"state {c}": D["S"][h][:, i] for i, c in enumerate(seq.STATE)}; M = {f"mem{i}": D["mem"][h][:, i] for i in range(12)}
    out["trees, at the hit"] = X; out["trees, before"] = E
    out["flight, at the hit"] = pd.DataFrame({**fl, **S, **M}, index=X.index)
    out["flight, before"] = pd.DataFrame({**{k: v for k, v in fl.items() if "lag1" not in k}, **{k: S[f"state {k[6:]}"] for k in ("state same_side", "state first")}, **{k: v for k, v in M.items() if k in ("mem0", "mem1", "mem2", "mem3", "mem4", "mem10")}}, index=X.index)
    return out


def scramble(x, i, rng, all_=False):
    cols = [c for c in x if c.startswith("f3_") or c.startswith("landing_")] + (FEET + ["hit_cx", "hit_cy"] if all_ else [])
    for c in cols:
        x.loc[i, c] = x[c].to_numpy(float)[rng.integers(0, len(x), len(i))]
    x.loc[i, "type"] = rng.choice(SHOT_TYPES, len(i))


def job(a):
    r, x, lab, fps = a; rng = np.random.default_rng(r); x = x.sort_values(["match", "set", "rally", "frame"], kind="stable").reset_index(drop=True); D = seq.queries(lab, x.assign(rally_id=x.match + "_" + x.set.astype(str) + "_" + x.rally.astype(str)))
    q = D[(D.hit >= 0) & (D.n_hist > 0)]; q = q.assign(match=lab.match.loc[q.lab_idx].to_numpy()).groupby("match").sample(1, random_state=r); last = q.set_index("match").hit; keep = lab.index.isin(q.lab_idx)
    lb = lab.assign(is_target=keep); lb = lb[lb.rally_id.isin(set(lab.rally_id.loc[q.lab_idx]))]; res = []
    full = inputs(lb, x, fps); cut = x[np.arange(len(x)) <= x.match.map(last).to_numpy()].copy()
    for name in ("at the hit", "before"):
        c = cut.copy(); scramble(c, last.to_numpy(), rng, name == "before")
        if name == "before":
            scramble(c, last.to_numpy() - 1, rng)
        new = inputs(lb, c.reset_index(drop=True), fps)
        for k in full:
            if k.endswith(name):
                A, B = full[k], new[k].reindex(full[k].index)
                for col in A:
                    u, v = pd.to_numeric(A[col], errors="coerce").to_numpy(float), pd.to_numeric(B[col], errors="coerce").to_numpy(float)
                    if A[col].dtype == object and np.isnan(u).all():
                        d = (A[col].astype(str) != B[col].astype(str)).to_numpy(); s = 0 * d
                    else:
                        d = ~(np.isclose(u, v, rtol=1e-6, atol=1e-6) | (np.isnan(u) & np.isnan(v))); s = np.nan_to_num(abs(u - v)) * d
                    res.append((k, col, d.sum(), len(d), s.max() if len(s) else 0))
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--file", required=True); ap.add_argument("--rounds", type=int, default=8); ap.add_argument("--procs", type=int, default=4); a = ap.parse_args()
    x = pd.read_csv(a.file); lab = label_table("A", x.match.unique()); x = x[x.match.isin(set(lab.match))]; h = seq.label_rate(seq.hits_table(x)); fps = h.groupby("match").fps.first()
    with mp.get_context("fork").Pool(a.procs) as pool:
        R = pd.DataFrame([r for o in pool.imap_unordered(job, [(r, x, lab, fps) for r in range(a.rounds)]) for r in o], columns=["model", "input", "changed", "n", "largest"])
    G = R.groupby(["model", "input"], sort=False).agg(changed=("changed", "sum"), n=("n", "sum"), largest=("largest", "max")).reset_index()
    for k, g in G.groupby("model", sort=False):
        b = g[g.changed > 0].sort_values("changed", ascending=False); print(f"{k}: {len(g)} inputs, {g.n.iloc[0]} targets, {len(b)} inputs change"); print(b.head(40).to_string(index=False) if len(b) else "")


if __name__ == "__main__":
    main()
