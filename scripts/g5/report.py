"""Goal-5 report: accept-rule decisions (g5 and g1) along the climb, per-player gains and gain by
rally of the match, averaged over seeds. Prints Markdown tables for the README.

    python scripts/g5/report.py [--decide]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from rallychain.eval import ledger  # noqa: E402
from rallychain.eval.accept import decide  # noqa: E402

CLIMB = ["lgbm_fe5_n", "lgbm_fe5_n+online", "lgbm_fe5_n+online_ctx", "lgbm_fe5_n+online_ctx_hl"]
CX = {"lgbm_fe5_n": 1.5, "lgbm_fe5_n+bias": 2.5, "lgbm_fe5_n+online": 1.7, "lgbm_fe5_n+online_ctx": 2.0,
      "lgbm_fe5_n+online_ctx_hl": 2.1}


def mean_overall(goal, model, split):
    rs = ledger.runs(goal, model, split)
    keys = [k for k, v in next(iter(rs.values()))["overall"].items() if isinstance(v, (int, float))]
    return {k: float(np.mean([r["overall"][k] for r in rs.values()])) for k in keys}, len(rs)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--decide", action="store_true"); a = ap.parse_args()
    if a.decide:
        if not any(r.get("model") == "lgbm_fe5_n" for r in ledger.read("baseline", "g5")):
            ledger.append("baseline", goal="g5", model="lgbm_fe5_n",
                          note="shared next-shot model (lgbm_fe5, nested refit), no adapter: gain 0 by definition")
        for goal in ("g5", "g1"):
            inc = "lgbm_fe5_n"
            for cand in ["lgbm_fe5_n+bias"] * (goal == "g5") + CLIMB[1:]:
                d = decide(goal, cand, inc, complexity=CX)
                print(goal, cand, "vs", inc, d["accepted"], d["reason"],
                      {s: (round(d[s]["mean"], 4), round(d[s]["se"], 4), d[s]["folds_better"]) for s in ("split_A", "split_B") if s in d})
                if d["accepted"]:
                    inc = cand
    print("\n| Model | NLL | Top-1 | Top-3 | ECE | G5 mean gain | players gaining | worst loss |")
    print("|---|---|---|---|---|---|---|---|")
    for m in ["lgbm_fe5_n", "lgbm_fe5_n+bias"] + CLIMB[1:]:
        g5, n5 = mean_overall("g5", m, "A")
        try:
            g1, _ = mean_overall("g1", m, "A")
            g1s = f"{g1['nll']:.3f} | {100 * g1['top1']:.1f}% | {100 * g1['top3']:.1f}% | {100 * g1['ece']:.1f}%"
        except StopIteration:
            g1s = f"{g5['nll_tailored']:.3f} | | | "
        print(f"| {m} | {g1s} | {g5['mean_nll_gain']:+.4f} | {100 * g5['frac_players_gain']:.0f}% | {g5['worst_player_loss']:.4f} |")
    # per-player, best model, seeds averaged
    best = CLIMB[-1]
    rows = {}
    for r in ledger.runs("g5", best, "A").values():
        for p, (g, n) in r["players"].items():
            rows.setdefault(p, [n, []])[1].append(g)
    print(f"\nPer player ({best}, split A, mean of seeds):\n\n| Player | Matches | NLL gain |\n|---|---|---|")
    for p, (n, gs) in sorted(rows.items(), key=lambda kv: -kv[1][0]):
        print(f"| {p} | {n} | {np.mean(gs):+.4f} |")
    for c in ledger.read("curve", "g5"):
        print("curve", c["model"], c["params"], {k: round(v, 4) for k, v in c["gain_vs_matches"].items()})


if __name__ == "__main__":
    main()
