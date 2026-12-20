"""Gain of the best online adapter by rally of the match (how fast it learns a player), split A,
seeds averaged. Recomputes the adapter with the per-fold params logged in the ledger."""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from rallychain.eval import ledger  # noqa: E402
from rallychain.tailor.adapt import nll_rows  # noqa: E402
from rallychain.tailor.evaluate import load_meta, logits, online_full  # noqa: E402

MODEL = sys.argv[1] if len(sys.argv) > 1 else "lgbm_fe5_n+online_ctx_hl"
meta = load_meta("A")
bins = pd.cut(meta["rally_ord"], [-1, 0, 2, 5, 10, 20, 40, 200],
              labels=["1", "2-3", "4-6", "7-11", "12-21", "22-41", "42+"])
out = []
for seed, r in sorted(ledger.runs("g5", MODEL, "A").items()):
    oof = dict(np.load(f"results/oof/g5/lgbm_fe5/A_s{seed}.npz")); y = oof["y"]; L = logits(oof["P_outer"])
    g = np.zeros(len(y))
    for k in range(5):
        te = meta["fold"] == k
        prm = [None if v is None else float(v) for v in r["params"][str(k)]]
        g[te] = nll_rows(L[te], y[te]) - nll_rows(L[te] + online_full(L, y, meta, te, *prm)[te], y[te])
    out.append(pd.Series(g).groupby(bins, observed=True).mean())
t = pd.concat(out, axis=1).mean(axis=1)
n = pd.Series(1, index=range(len(bins))).groupby(bins, observed=True).size()
print("| Rally of the match | " + " | ".join(t.index) + " |")
print("|---" * (len(t) + 1) + "|")
print("| Strokes | " + " | ".join(f"{v:,}" for v in n) + " |")
print("| NLL gain | " + " | ".join(f"{v:+.4f}" for v in t) + " |")
