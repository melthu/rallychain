"""Score a per-player adapter (goal 5) on top of the frozen shared model's nested out-of-fold
predictions (scripts/g5/nested_oof.py), log to results/ledger.jsonl.

    python scripts/g5/run.py bias --splits A B --seeds 0 1 2
    python scripts/g5/run.py shared --splits A B --seeds 0 1 2      # the no-adapter baseline (gain 0)
    python scripts/g5/run.py bias --curve --splits A --seeds 0      # gain vs matches seen (1, 2, 4, 8)
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from rallychain.eval import ledger  # noqa: E402
from rallychain.eval.scorers import check_gates  # noqa: E402
from rallychain.tailor import adapt  # noqa: E402
from rallychain.eval.scorers import score_g1  # noqa: E402
from rallychain.tailor.evaluate import load_meta, run, run_online, summarize  # noqa: E402

LAM = [3.0, 10.0, 30.0, 100.0, 300.0]
ADAPTERS = {  # name -> (constructor, grid of constructor args, complexity, note)
    "bias": (lambda l: adapt.Bias(l), [(l,) for l in LAM], 1.0,
             "one shrunk 18-vector logit offset per hitter, penalty by inner CV"),
    "opp": (lambda l, lo: adapt.Opp(l, lo), [(l, lo) for l in (10., 30., 100.) for lo in (30., 100., 300., 1000.)], 2.0,
            "hitter offset + opponent offset"),
    "ctx": (lambda l, lc: adapt.Ctx(l, lc), [(l, lc) for l in (10., 30., 100.) for lc in (30., 100., 300., 1000.)], 3.0,
            "hitter offset + per (hitter, previous shot type) offset shrunk toward it"),
    "factor": (lambda l, lz: adapt.Factor(l, lz), [(l, lz) for l in (30.,) for lz in (3., 10., 30.)], 2.5,
               "hitter offset + Maia4All-style low-rank context adapter B[prev] z_p (r=4)"),
}
ONLINE = {  # within-match adapters: name -> (grid of (lam, lam_ctx, half_life), complexity, note)
    "online": ([(l, None, None) for l in (3., 10., 30.)], 1.2,
               "online hitter offset from earlier rallies of the same match (shrunk, penalty by inner CV)"),
    "online_ctx": ([(10., lc, None) for lc in (10., 30., 100.)] + [(10., None, None)], 1.5,
                   "online hitter offset + online (hitter, previous shot type) offset"),
    "online_ctx_hl": ([(10., lc, hl) for lc in (30.,) for hl in (40., None)] + [(10., None, 40.)], 1.6,
                      "online_ctx with older rallies down-weighted (half-life in rallies)"),
}


def cx_of(name):
    return 0 if name == "shared" else ADAPTERS[name][2] if name in ADAPTERS else ONLINE[name][1]


def log_g1(name, split, seed, P, oof, meta, cx, note):
    """Also log the tailored predictor as a G1 next-shot model (same rows, folds, metrics)."""
    s = score_g1(P, oof["y"], meta["fold"])
    from rallychain.eval.scorers import check_gates
    ledger.append("run", goal="g1", model=name, split=split, seed=seed, overall=s["overall"],
                  per_fold=s["per_fold"], gates=check_gates("g1", s["overall"]), complexity=cx,
                  oof=oof_file(split, seed), note=note)
    return s["overall"]


def oof_file(split, seed):
    return f"results/oof/g5/lgbm_fe5/{split}_s{seed}.npz"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("adapter"); ap.add_argument("--splits", nargs="+", default=["A"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0]); ap.add_argument("--curve", action="store_true")
    ap.add_argument("--note", default="")
    ap.add_argument("--curve-params", nargs="+", type=float, help="fixed adapter params for the curve (default: fold-0 choice)")
    a = ap.parse_args()
    for split in a.splits:
        meta = load_meta(split)
        for seed in a.seeds:
            oof = dict(np.load(oof_file(split, seed)))
            assert (oof["idx"] == meta["idx"]).all()
            t0 = time.time()
            if a.adapter == "shared":
                ns = adapt.nll_rows(np.log(np.clip(oof["P_outer"], 1e-12, 1)), oof["y"]); nt = ns; chosen = {}
                g1 = log_g1("lgbm_fe5_n", split, seed, oof["P_outer"], oof, meta, 1.5,
                            "lgbm_fe5 refit by scripts/g5/nested_oof.py (outer models; reference for adapters)")
                print("g1", g1)
            elif a.adapter in ONLINE:
                grid, cx, note = ONLINE[a.adapter]
                ns, nt, Pt, chosen = run_online(oof, meta, grid)
                g1 = log_g1(f"lgbm_fe5_n+{a.adapter}", split, seed, Pt, oof, meta, 1.5 + cx - 1, note)
                print("g1", g1)
            else:
                make, grid, cx, note = ADAPTERS[a.adapter]
                ns, nt, seen, chosen = run(make, grid, oof, meta, seed=seed)
            s = summarize(ns, nt, meta)
            if a.curve:
                curve = {}
                fixed = tuple(a.curve_params) if a.curve_params else chosen[0]
                for cap in (1, 2, 4, 8):
                    gs = []
                    for rep in range(3):
                        _, nt_c, seen_c, _ = run(make, grid, oof, meta, match_cap=cap, seed=100 * rep + cap,
                                                 fixed=fixed)
                        g = ns - nt_c
                        el = (meta["n_matches"][meta["hitter"]] >= cap + 2) & (seen_c == cap)
                        gs.append(float(np.mean([g[el & (meta["hitter"] == p)].mean()
                                                 for p in np.unique(meta["hitter"][el])])))
                    curve[cap] = float(np.mean(gs))
                    print(f"  matches seen {cap}: player-mean gain {curve[cap]:+.4f}", flush=True)
                ledger.append("curve", goal="g5", model=f"lgbm_fe5_n+{a.adapter}", split=split, seed=seed,
                              gain_vs_matches=curve, params=fixed)
                continue
            o = s["overall"]
            pf = {"mean_nll_gain": s["per_fold"]["row_gain_eligible"], "row_gain_all": s["per_fold"]["row_gain"]}
            name = "lgbm_fe5_n" if a.adapter == "shared" else f"lgbm_fe5_n+{a.adapter}"
            rec = ledger.append("run", goal="g5", model=name, split=split, seed=seed, overall=o, per_fold=pf,
                                gates=check_gates("g5", o), complexity=cx_of(a.adapter),
                                params={str(k): v for k, v in chosen.items()},
                                players={r["name"]: [round(r["mean"], 4), int(r["n_matches"])] for _, r in s["players"].iterrows()},
                                secs=round(time.time() - t0), note=a.note)
            print(f"{name} {split} s{seed} -> {rec['id']} " + " ".join(f"{k} {v:.4f}" for k, v in o.items()) +
                  f" params {chosen} ({time.time() - t0:.0f}s)", flush=True)
            print(s["players"][["name", "n_matches", "size", "mean"]].to_string(), flush=True)


if __name__ == "__main__":
    main()
