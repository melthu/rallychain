"""Results table + summary figure for the neural models (reads results/nn_metrics.jsonl and the
baseline rows of results/metrics.jsonl; the last line per model wins)."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROWS = [  # (model key, label, group)
    ("markov2", "Markov, order 2", "baseline"),
    ("lgbm_default+noid+reg", "LightGBM, no player ids", "baseline"),
    ("lgbm_contact+reg", "LightGBM, at contact (the bar)", "baseline"),
    ("nn_A", "A: rally transformer (dropout 0.1)", "A"),
    ("nn_A_drop3", "A: rally transformer (dropout 0.3)", "A"),
    ("nn_A_gru", "A: GRU instead of transformer (dropout 0.1)", "A"),
    ("nn_A_gru3", "A: GRU (dropout 0.3)", "A"),
    ("nn_A_win1", "A: history = last stroke only", "A"),
    ("nn_A_win2", "A: history = last 2 strokes", "A"),
    ("nn_A_win4", "A: history = last 4 strokes", "A"),
    ("nn_A_nocontact", "A: without contact-time positions", "A"),
    ("nn_C_players", "C: A + player vectors", "C"),
    ("nn_C_memory", "C: A + memory of earlier rallies", "C"),
    ("nn_C_players_memory", "C: A + players + memory", "C"),
    ("nn_C_gru_players", "C: GRU + player vectors", "C"),
    ("nn_C_gru_players_memory", "C: GRU + players + memory", "C"),
    ("nn_B", "B: stroke autoencoder + transformer", "B"),
    ("nn_B_nopre", "B: same, no autoencoder pretraining", "B"),
    ("nn_B2_vq", "B2: + 128-code shot vocabulary (VQ)", "B"),
    ("nn_B_players_memory", "B: + players + memory", "B"),
    ("blend_nn_A_gru+lgbm", "D: GRU (A) + LightGBM", "D"),
    ("blend_nn_C_players+lgbm", "D: C players + LightGBM", "D"),
    ("blend_nn_C_memory+lgbm", "D: C memory + LightGBM", "D"),
    ("blend_nn_C_gru_players+lgbm", "D: C GRU + players + LightGBM", "D"),
    ("blend_nn_C_gru_players_memory+lgbm", "D: C GRU + players + memory + LightGBM", "D"),
]


def load(path):
    out = {}
    try:
        for line in open(path):
            r = json.loads(line); out[r["model"]] = r
    except FileNotFoundError:
        pass
    return out


def main():
    m = {**load("results/metrics.jsonl"), **load("results/nn_metrics.jsonl")}
    lines = ["| Model | Seeds | Top-1 | 95% CI (by match) | Top-3 | NLL | ECE | Macro-F1 | Landing NLL | Landing error | Folds above the bar |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    bar = m["lgbm_contact+reg"]
    shown = []
    for key, label, grp in ROWS:
        if key not in m:
            continue
        r = m[key]; shown.append((key, label, grp, r))
        ci = r.get("top1_ci95")
        land = (f"{r['land_nll']:.2f} | {r['land_med_cm_truetype'] / 100:.2f} m" if "land_nll" in r else "— | —")
        wins = "—"
        if "per_fold_top1" in r and grp != "baseline" and "per_fold_top1" in bar:
            wins = f"{sum(a > b for a, b in zip(r['per_fold_top1'], bar['per_fold_top1']))}/5"
        lines.append(f"| {label} | {r.get('seeds', '—')} | {r['top1']:.1%} | "
                     f"{ci[0]:.1%}–{ci[1]:.1%} | {r['top3']:.1%} | {r['nll']:.3f} | {r['ece']:.1%} | "
                     f"{r['macro_f1']:.3f} | {land} | {wins} |")
    g = m.get("landing_type_only_gmm")
    if g:
        lines.append(f"| Landing reference: per-type mixture, no context | — | — | — | — | — | — | — | "
                     f"{g['land_nll']:.2f} | {g['land_med_cm_truetype'] / 100:.2f} m | — |")
    open("results/nn_results_table.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # figure: top-1 with CI and NLL, one row per model
    colors = {"baseline": "#666666", "A": "#257de0", "B": "#00b894", "C": "#6a4ce2", "D": "#f47230"}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 0.38 * len(shown) + 1.2), sharey=True)
    for i, (key, label, grp, r) in enumerate(shown):
        y = len(shown) - i
        ci = r["top1_ci95"]
        a1.plot(ci, [y, y], color=colors[grp], lw=2, alpha=0.5)
        a1.plot(r["top1"], y, "o", color=colors[grp], ms=8, mec="white", mew=2)
        a2.plot(r["nll"], y, "o", color=colors[grp], ms=8, mec="white", mew=2)
    for ax, v in ((a1, bar["top1"]), (a2, bar["nll"])):
        ax.axvline(v, color="#191919", lw=1, ls="--")
        ax.grid(axis="x", color="#e5e5e5"); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    a1.set_yticks([len(shown) - i for i in range(len(shown))], [s[1] for s in shown], fontsize=9)
    a1.set_xlabel("Top-1 accuracy (dot) and 95% CI by match; dashed = LightGBM at contact")
    a2.set_xlabel("Type log loss (NLL, lower is better)")
    a1.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
    a2.set_xlim(1.28, 1.40)
    fig.suptitle("Next-shot type, 5-fold CV by match on the 80 dev matches (62,209 targets)", fontsize=11)
    fig.tight_layout()
    fig.savefig("results/figures/nn_accuracy.png", dpi=130)


if __name__ == "__main__":
    main()
