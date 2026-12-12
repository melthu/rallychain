"""Results table (markdown) + confusion matrix, calibration and per-class plots from out-of-fold predictions."""
import json, os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rallychain.data import SHOT_TYPES
from rallychain.metrics import reliability

INK, QUIET, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
plt.rcParams.update({"font.size": 10, "axes.edgecolor": QUIET, "axes.labelcolor": INK, "xtick.color": QUIET,
                     "ytick.color": QUIET, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
LABEL = {"majority": "Most common shot", "markov1": "Markov, order 1", "markov2": "Markov, order 2",
         "hmm4": "HMM, 4 states", "hmm8": "HMM, 8 states", "hmm16": "HMM, 16 states", "hmm32": "HMM, 32 states",
         "lgbm_strict+reg": "LightGBM, strict", "lgbm_default+noid+reg": "LightGBM, default, no player ids",
         "lgbm_default+reg": "LightGBM, default", "lgbm_contact+reg": "LightGBM, at contact",
         "lgbm_leaky+reg": "LightGBM, leaky (demo only)"}

rows = {}
for l in open("results/metrics.jsonl"):
    r = json.loads(l); rows[r["model"]] = r  # last run wins
order = [m for m in LABEL if m in rows]

# results table
lines = ["| Model | Top-1 | 95% CI (by match) | Top-3 | NLL | ECE | Macro-F1 |", "|---|---|---|---|---|---|---|"]
for m in order:
    r = rows[m]; ci = r.get("top1_ci95", [np.nan, np.nan])
    lines.append(f"| {LABEL[m]} | {r['top1']*100:.1f}% | {ci[0]*100:.1f}–{ci[1]*100:.1f} | {r['top3']*100:.1f}% | {r['nll']:.3f} | {r['ece']*100:.1f}% | {r['macro_f1']:.3f} |")
open("results/results_table.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))

def load(m):
    z = np.load(f"results/oof/{m}.npz"); return z["P"], z["y"]

# 1. headline bars: top-1 and top-3 per model
fig, ax = plt.subplots(figsize=(8, 0.42 * len(order) + 1.6))
yy = np.arange(len(order))[::-1]
for i, m in enumerate(order):
    r = rows[m]
    ax.barh(yy[i] + 0.18, r["top3"] * 100, 0.34, color=SERIES[0], alpha=0.35)
    ax.barh(yy[i] - 0.18, r["top1"] * 100, 0.34, color=SERIES[0])
    ci = r.get("top1_ci95")
    if ci: ax.plot([ci[0] * 100, ci[1] * 100], [yy[i] - 0.18] * 2, color=INK, lw=1)
    ax.text(r["top1"] * 100 + 1, yy[i] - 0.18, f"{r['top1']*100:.1f}%", va="center", fontsize=9, color=INK)
    ax.text(r["top3"] * 100 + 1, yy[i] + 0.18, f"{r['top3']*100:.1f}%", va="center", fontsize=9, color=QUIET)
ax.set_yticks(yy); ax.set_yticklabels([LABEL[m] for m in order]); ax.set_xlim(0, 105)
ax.set_xlabel("Accuracy on held-out folds (%)", labelpad=2); ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=SERIES[0], label="top-1 (line = 95% CI over matches)"), Patch(color=SERIES[0], alpha=0.35, label="top-3")],
          loc="upper left", bbox_to_anchor=(0, -0.09), ncol=2, frameon=False, fontsize=9)
ax.set_title("Next shot type (18-way output), 5-fold CV on 80 dev matches", loc="left", color=INK, fontsize=11)
fig.tight_layout(); fig.savefig("results/figures/accuracy.png", dpi=160); plt.close(fig)

# 2. calibration (reliability of top-1 confidence) for one model per family
fam = [m for m in ["markov2", "hmm16", "lgbm_default+reg", "lgbm_contact+reg"] if m in rows]
fig, ax = plt.subplots(figsize=(5.2, 5))
ax.plot([0, 1], [0, 1], ls="--", color=QUIET, lw=1)
for i, m in enumerate(fam):
    P, y = load(m); R = reliability(P, y, 10)
    ax.plot(R[:, 0], R[:, 1], "-o", color=SERIES[i], lw=2, ms=5, label=f"{LABEL[m]} (ECE {rows[m]['ece']*100:.1f}%)")
ax.set_xlabel("Predicted probability of the top-1 shot"); ax.set_ylabel("How often the top-1 shot was played")
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.grid(color=GRID); ax.legend(frameon=False, fontsize=8.5, loc="upper left")
ax.set_title("Calibration: on the dashed line = honest", loc="left", color=INK, fontsize=11)
fig.tight_layout(); fig.savefig("results/figures/calibration.png", dpi=160); plt.close(fig)

# 3. confusion matrices (row-normalised: of shots actually played, share predicted as each)
for m in [x for x in ["markov2", "lgbm_default+reg", "lgbm_contact+reg"] if x in rows]:
    P, y = load(m); pred = P.argmax(1)
    C = np.zeros((18, 18)); np.add.at(C, (y, pred), 1)
    n = C.sum(1, keepdims=True); Cn = C / np.maximum(n, 1)
    fig, ax = plt.subplots(figsize=(8.6, 7.0))
    ax.imshow(Cn, cmap="Blues", vmin=0, vmax=1)
    for i in range(18):
        for j in range(18):
            if Cn[i, j] >= 0.05:
                ax.text(j, i, f"{Cn[i,j]*100:.0f}", ha="center", va="center", fontsize=7, color="white" if Cn[i, j] > 0.5 else INK)
    lab = [f"{s} ({int(n[i,0])})" for i, s in enumerate(SHOT_TYPES)]
    ax.set_yticks(range(18)); ax.set_yticklabels(lab, fontsize=8); ax.set_ylim(17.5, 1.5)  # serves never follow stroke 1
    ax.set_xticks(range(18)); ax.set_xticklabels(SHOT_TYPES, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("Played (count)"); ax.set_xlabel("Predicted (top-1)")
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title(f"{LABEL[m]}: % of each played shot by predicted shot (≥5% shown)", loc="left", color=INK, fontsize=10.5)
    fig.tight_layout(); fig.savefig(f"results/figures/confusion_{m}.png", dpi=160); plt.close(fig)

# 4. per-class recall, Markov vs best LightGBM
cmp = [m for m in ["markov2", "hmm16", "lgbm_default+reg", "lgbm_contact+reg"] if m in rows]
fig, ax = plt.subplots(figsize=(8, 7))
cls = list(range(2, 18)); yy = np.arange(len(cls))[::-1]; w = 0.8 / len(cmp)  # serves never follow stroke 1
for i, m in enumerate(cmp):
    P, y = load(m); rec = [(P[y == c].argmax(1) == c).mean() * 100 for c in cls]
    ax.barh(yy + (len(cmp) / 2 - i - 0.5) * w, rec, w, color=SERIES[i], label=LABEL[m])
ax.set_yticks(yy); ax.set_yticklabels([SHOT_TYPES[c] for c in cls]); ax.set_xlabel("Top-1 recall: % of times the played shot was the top prediction")
ax.grid(axis="x", color=GRID); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=9, loc="lower right")
ax.set_title("Which shots each model gets right", loc="left", color=INK, fontsize=11)
fig.tight_layout(); fig.savefig("results/figures/per_class_recall.png", dpi=160); plt.close(fig)
