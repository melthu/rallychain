"""Best-shot analysis on top of run_value.py's out-of-fold predictions.

    python scripts/analyze_value.py
Writes results/value/*.csv and results/value/figures/*.png

Methods (all out-of-fold, dev matches only):
  * per-shot "win probability added" dV = [1 - V(s_{t+1}) or the outcome] - V(s_t)
  * decision contexts (rear-court overhead, front court, ...): compare the shots players actually
    choose there with an AIPW (doubly robust) estimate that adjusts for the state:
        mu_a = mean[ Q(s,a) + 1{A=a} (Y - Q(s,a)) / pi(a|s) ]
    Q = out-of-fold LightGBM Q(state, shot), pi = out-of-fold behaviour policy renormalised to the
    context's shot set and clipped at 0.03. 95% CI = bootstrap over matches.
  * greedy shot policy argmax_a Q(s,a) among shots pros actually play there (pi >= 0.05),
    scored by the direct method and doubly robust one-step off-policy evaluation.
"""
from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rallychain.data import TYPE2ID  # noqa: E402
from rallychain.value import SHOT_NAMES, UNIT_M  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "value")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)

TEXT, TEXT2, GRID = "#191919", "#666666", "#d9d9d9"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
DIV = LinearSegmentedColormap.from_list("div", ["#c43a3b", "#ec4647", "#f5a3a3", "#efefef",
                                                "#9dc8f7", "#257de0", "#1757ac"])
SEQ = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0e3d7e"])
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlecolor": TEXT,
                     "axes.spines.top": False, "axes.spines.right": False})

R = pd.read_pickle(os.path.join(OUT, "oof.pkl"))
d = R["d"].reset_index(drop=True)
for k in ["v", "dv", "q_type", "q_exec", "td"]:
    d[k] = R[k]
QCF, PI = R["q_type_cf"], R["pi"]
d["shot"] = d.y.map(dict(enumerate(SHOT_NAMES)))
d["winner_now"] = (d.is_last & (d.win == 1)).astype(int)
d["error_now"] = (d.is_last & (d.win == 0)).astype(int)
rng = np.random.default_rng(0)
MATCHES = d.match.unique()
BOOT = [rng.choice(MATCHES, len(MATCHES)) for _ in range(300)]


def boot_rows(idx_matches):
    """row indices for a bootstrap resample of matches (with repeats)"""
    by = d.groupby("match").indices
    return np.concatenate([by[m] for m in idx_matches])


# --------------------------------------------------------------------------- 1. calibration
def fig_calibration():
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for key, lab, c in [("v", "V(state)", BLUE), ("q_exec", "Q(state, shot, landing)", ORANGE)]:
        b = pd.qcut(d[key], 15, duplicates="drop")
        g = d.groupby(b, observed=True).agg(p=(key, "mean"), y=("win", "mean"))
        ax[0].plot(g.p, g.y, "o-", color=c, lw=2, ms=6, label=lab)
    ax[0].plot([0.2, 0.8], [0.2, 0.8], color=GRID, lw=1, zorder=0)
    ax[0].set(xlabel="predicted P(hitter wins rally)", ylabel="observed win rate",
              title="Calibration (out-of-fold, 15 bins)")
    ax[0].legend(frameon=False)
    from sklearn.metrics import roc_auc_score
    ks = range(0, 9)
    for key, lab, c in [("v", "V(state)", BLUE), ("q_exec", "Q(state, shot, landing)", ORANGE)]:
        a = [roc_auc_score(d.win[d.to_end == k], d[key][d.to_end == k]) for k in ks]
        ax[1].plot(list(ks), a, "o-", color=c, lw=2, ms=6, label=lab)
    ax[1].axhline(0.5, color=GRID, lw=1, zorder=0)
    ax[1].set(xlabel="strokes before the rally ends (0 = the last stroke)", ylabel="AUC",
              title="How far ahead can the winner be told?")
    ax[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "calibration.png"), dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- 2. per-shot table
def shot_table():
    t = d.groupby("shot").agg(n=("win", "size"), win_rate=("win", "mean"),
                              ends_as_winner=("winner_now", "mean"), ends_as_error=("error_now", "mean"),
                              v_when_chosen=("v", "mean"), dv_mean=("dv", "mean"))
    t = t[t.n >= 300].sort_values("dv_mean", ascending=False)
    t.round(4).to_csv(os.path.join(OUT, "shot_table.csv"))
    return t


# --------------------------------------------------------------------------- 3. contexts + AIPW
CONTEXTS = {
    "rear court, overhead (contact > 4.5 m from net, hit above the net)":
        (lambda x: (x.hit_height == 1) & (x.c_dep * UNIT_M > 4.5),
         ["smash", "half smash", "drop", "passive drop", "clear"]),
    "mid court, overhead (2.5-4.5 m)":
        (lambda x: (x.hit_height == 1) & (x.c_dep * UNIT_M).between(2.5, 4.5),
         ["smash", "half smash", "drop", "clear", "drive"]),
    "front court, below the net (< 2.5 m)":
        (lambda x: (x.hit_height == 2) & (x.c_dep * UNIT_M < 2.5),
         ["net", "cross net", "lift", "push", "short return"]),
    "front court, above the net (< 2.5 m)":
        (lambda x: (x.hit_height == 1) & (x.c_dep * UNIT_M < 2.5),
         ["net kill", "net", "push", "short return", "drive"]),
    "returning a smash or half smash":
        (lambda x: x.prev1.isin([TYPE2ID["smash"], TYPE2ID["half smash"]]),
         ["short return", "lift", "long return", "defensive return drive", "drive"]),
}


def aipw(idx, acts, y):
    a_ids = [TYPE2ID[a] for a in acts]
    Q = QCF[np.ix_(idx, a_ids)]
    pi = PI[np.ix_(idx, a_ids)]
    pi = pi / pi.sum(1, keepdims=True)
    pi = np.clip(pi, 0.03, None)
    A = d.y.values[idx]
    Y = y[idx]
    out = {}
    for j, a in enumerate(a_ids):
        ind = (A == a).astype(float)
        out[acts[j]] = Q[:, j] + ind * (Y - Q[:, j]) / pi[:, j]
    return pd.DataFrame(out, index=idx)


def context_tables():
    rows = []
    y = d.win.values.astype(float)
    for name, (mask, acts) in CONTEXTS.items():
        m = mask(d).fillna(False).values & d.shot.isin(acts).values
        idx = np.where(m)[0]
        scores = aipw(idx, acts, y)
        sub = d.iloc[idx]
        bmatch = d.match.values[idx]
        groups = pd.Series(np.arange(len(idx))).groupby(bmatch).indices
        ref = acts[0]
        boots = []
        for bm in BOOT:
            r = np.concatenate([groups[k] for k in bm if k in groups])
            boots.append(scores.iloc[r].mean())
        boots = pd.DataFrame(boots)
        for a in acts:
            s = sub.shot == a
            rows.append(dict(context=name, shot=a, n=int(s.sum()), share=s.mean(),
                             raw_win=sub.win[s].mean(), ends_winner=sub.winner_now[s].mean(),
                             ends_error=sub.error_now[s].mean(),
                             state_value_when_chosen=sub.v[s].mean(),
                             model_Q=QCF[idx, TYPE2ID[a]].mean(),
                             aipw=scores[a].mean(),
                             aipw_lo=boots[a].quantile(0.025), aipw_hi=boots[a].quantile(0.975),
                             vs_first=scores[a].mean() - scores[ref].mean(),
                             vs_first_lo=(boots[a] - boots[ref]).quantile(0.025),
                             vs_first_hi=(boots[a] - boots[ref]).quantile(0.975)))
    t = pd.DataFrame(rows)
    t.round(4).to_csv(os.path.join(OUT, "contexts_aipw.csv"), index=False)
    return t


def fig_contexts(t):
    ctxs = list(CONTEXTS)
    fig, axes = plt.subplots(len(ctxs), 1, figsize=(8, 2.1 * len(ctxs)), sharex=True)
    for ax, c in zip(axes, ctxs):
        s = t[(t.context == c) & (t.n >= 100)].iloc[::-1]
        yy = np.arange(len(s))
        ax.errorbar(s.aipw, yy, xerr=[s.aipw - s.aipw_lo, s.aipw_hi - s.aipw], fmt="o", color=BLUE,
                    ms=7, lw=2, capsize=0, label="adjusted for the situation (AIPW, 95% CI)")
        ax.plot(s.raw_win, yy, "|", color=ORANGE, ms=14, mew=2.5, label="raw win rate when chosen")
        ax.set_yticks(yy, [f"{a}  ({p:.0%})" for a, p in zip(s.shot, s.share)])
        ax.axvline(0.5, color=GRID, lw=1, zorder=0)
        ax.set_title(c, loc="left", fontsize=10)
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    axes[-1].set_xlabel("P(hitter wins the rally)   (share of shots played in that situation in brackets; "
                       "shots with < 100 examples left out)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "contexts_aipw.png"), dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- 4. court maps
def court(ax, half="own"):
    w, sl = 150, 127.6  # doubles / singles half-widths in court units
    if half == "own":
        ys = [0, 330]
        lines = [(0, 330, -w, -w), (0, 330, w, w), (0, 330, -sl, -sl), (0, 330, sl, sl)]
        hz = [0, 97.5, 292.6, 330]
    else:
        ys = [-330, 0]
        lines = [(-330, 0, -w, -w), (-330, 0, w, w), (-330, 0, -sl, -sl), (-330, 0, sl, sl)]
        hz = [0, -97.5, -292.6, -330]
    for y0, y1, x0, x1 in lines:
        ax.plot([x0, x1], [y0, y1], color=TEXT2, lw=0.8)
    for y in hz:
        ax.plot([-w, w], [y, y], color=TEXT2, lw=0.8 if y else 2)
    c0, c1 = (97.5, 330) if half == "own" else (-330, -97.5)
    ax.plot([0, 0], [c0, c1], color=TEXT2, lw=0.8)
    ax.set_xlim(-160, 160)
    ax.set_ylim(*ys) if half == "own" else ax.set_ylim(-340, 0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ticks = np.array([0, 2, 4, 6])
    ax.set_yticks(ticks / UNIT_M if half == "own" else -ticks / UNIT_M, [f"{t} m" for t in ticks], fontsize=7)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def grid_mean(x, y, v, xb, yb, min_n):
    H = np.full((len(yb) - 1, len(xb) - 1), np.nan)
    N = np.zeros_like(H)
    xi, yi = np.digitize(x, xb) - 1, np.digitize(y, yb) - 1
    for i in range(len(yb) - 1):
        for j in range(len(xb) - 1):
            m = (xi == j) & (yi == i)
            N[i, j] = m.sum()
            if m.sum() >= min_n:
                H[i, j] = np.nanmean(v[m])
    return H, N


XB = np.linspace(-150, 150, 7)
XB4 = np.linspace(-150, 150, 5)
SHORT = {"defensive return drive": "def. drive", "back-court drive": "back drive", "short return": "short ret.",
         "long return": "long ret.", "passive drop": "pass. drop"}
YB_OWN = np.linspace(0, 330, 7)
YB_OPP = np.linspace(-330, 0, 7)


def fig_overhead_maps():
    """Smash vs half smash vs drop by contact point, rear/mid court overhead shots."""
    m = (d.hit_height == 1) & d.c_dep.notna() & (d.c_dep * UNIT_M > 2.5)
    idx = np.where(m)[0]
    sub = d.iloc[idx]
    pairs = [("smash", "drop"), ("smash", "half smash"), ("half smash", "drop"), ("clear", "drop")]
    fig, axes = plt.subplots(1, len(pairs), figsize=(3.1 * len(pairs), 4.6))
    lim = 0.06
    for ax, (a, b) in zip(axes, pairs):
        diff = QCF[idx, TYPE2ID[a]] - QCF[idx, TYPE2ID[b]]
        ok = (PI[idx, TYPE2ID[a]] >= 0.05) & (PI[idx, TYPE2ID[b]] >= 0.05)  # both realistic here
        H, N = grid_mean(sub.c_lat.values[ok], sub.c_dep.values[ok], diff[ok], XB, YB_OWN, 40)
        im = ax.pcolormesh(XB, YB_OWN, H, cmap=DIV, vmin=-lim, vmax=lim, edgecolors="white", lw=2)
        court(ax)
        for i in range(H.shape[0]):
            for j in range(H.shape[1]):
                if not np.isnan(H[i, j]):
                    ax.text((XB[j] + XB[j + 1]) / 2, (YB_OWN[i] + YB_OWN[i + 1]) / 2, f"{H[i, j]*100:+.1f}",
                            ha="center", va="center", fontsize=7.5, color=TEXT)
        ax.set_title(f"{a}\nminus {b}", fontsize=10)
    cb = fig.colorbar(im, ax=axes, orientation="horizontal", fraction=0.05, pad=0.06)
    cb.set_label("difference in modelled P(hitter wins rally), percentage points  (blue: first shot better)")
    fig.suptitle("Overhead shots from 2.5 m or deeper, by contact point (hitter's half; 0 m = net, 6.7 m = back line)", fontsize=10)
    fig.savefig(os.path.join(FIG, "overhead_maps.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_best_shot_map():
    """At each contact point, which shot has the highest modelled Q among realistic options?"""
    cols = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, "#008a17", "#6a4ce2", "#ec4647"]
    fig, axes = plt.subplots(1, 2, figsize=(8, 5.4))
    for ax, hh, title in [(axes[0], 1, "contact above the net"), (axes[1], 2, "contact below the net")]:
        m = (d.hit_height == hh) & d.c_dep.notna() & (d.ball_round > 1)
        idx = np.where(m)[0]
        sub = d.iloc[idx]
        q = QCF[idx].copy()
        q[PI[idx] < 0.05] = np.nan  # only shots pros actually play in that situation
        XB = XB4
        xi, yi = np.digitize(sub.c_lat, XB) - 1, np.digitize(sub.c_dep, YB_OWN) - 1
        lab = {}
        for i in range(len(YB_OWN) - 1):
            for j in range(len(XB) - 1):
                mm = (xi == j) & (yi == i)
                if mm.sum() < 60:
                    continue
                qm = np.nanmean(q[mm], 0)
                cnt = (~np.isnan(q[mm])).sum(0)
                qm[cnt < 0.3 * mm.sum()] = np.nan
                if np.all(np.isnan(qm)):
                    continue
                order = np.argsort(-np.nan_to_num(qm, nan=-1))
                best, second = order[0], order[1]
                lab[(i, j)] = (SHORT.get(SHOT_NAMES[best], SHOT_NAMES[best]), qm[best] - (qm[second] if not np.isnan(qm[second]) else qm[best]),
                               int(mm.sum()))
        names = sorted({v[0] for v in lab.values()})
        cmap = {n: cols[k % len(cols)] for k, n in enumerate(names)}
        for (i, j), (n, gap, cnt) in lab.items():
            ax.add_patch(plt.Rectangle((XB[j] + 2, YB_OWN[i] + 2), XB[j + 1] - XB[j] - 4,
                                       YB_OWN[i + 1] - YB_OWN[i] - 4, color=cmap[n], alpha=0.35 + min(gap, 0.05) * 10))
            ax.text((XB[j] + XB[j + 1]) / 2, (YB_OWN[i] + YB_OWN[i + 1]) / 2, f"{n}\n+{gap*100:.1f}",
                    ha="center", va="center", fontsize=8, color=TEXT)
        court(ax)
        ax.set_title(title, fontsize=10)
    fig.text(0.5, 0.02, "Cell = where the hitter meets the shuttle (hitter's half). Label = shot with the highest modelled "
             "P(win rally)\namong shots pros play there (policy >= 5%), and its margin over the runner-up in points. "
             "Darker = bigger margin.", ha="center", fontsize=7.5, color=TEXT2)
    fig.savefig(os.path.join(FIG, "best_shot_map.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_landing_maps():
    """Where to aim: raw win rate of the hitter by landing spot (opponent's half), per shot."""
    shots = ["smash", "half smash", "drop", "clear", "net", "lift"]
    fig, axes = plt.subplots(1, len(shots), figsize=(2.6 * len(shots), 3.9))
    for ax, s in zip(axes, shots):
        sub = d[(d.shot == s) & d.landing_dep.notna()]
        H, N = grid_mean(sub.landing_lat.values, sub.landing_dep.values, sub.dv.values, XB, YB_OPP, 30)
        im = ax.pcolormesh(XB, YB_OPP, H, cmap=DIV, vmin=-0.15, vmax=0.15, edgecolors="white", lw=2)
        court(ax, "opp")
        for i in range(H.shape[0]):
            for j in range(H.shape[1]):
                if not np.isnan(H[i, j]):
                    ax.text((XB[j] + XB[j + 1]) / 2, (YB_OPP[i] + YB_OPP[i + 1]) / 2, f"{H[i, j]*100:+.0f}",
                            ha="center", va="center", fontsize=7, color=TEXT)
        ax.set_title(f"{s} (n={len(sub):,})", fontsize=9)
    cb = fig.colorbar(im, ax=axes, orientation="horizontal", fraction=0.05, pad=0.04)
    cb.set_label("mean win probability added by the shot (dV, x100 = points), by where it landed on the opponent's side "
                 "(0 m = net); cells with < 30 shots blank")
    fig.savefig(os.path.join(FIG, "landing_maps.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- 5. greedy policy
def policy_eval():
    rows = []
    m = (d.y < 18).values & (d.ball_round > 1).values
    idx = np.where(m)[0]
    Q, Pi = QCF[idx], PI[idx]
    A, Y = d.y.values[idx], d.win.values[idx].astype(float)
    pi_a = np.clip(Pi[np.arange(len(idx)), A], 0.02, None)
    q_a = Q[np.arange(len(idx)), A]
    for thr in [0.2, 0.1, 0.05, 0.02]:
        q = np.where(Pi >= thr, Q, -np.inf)
        best = q.argmax(1)
        agree = best == A
        dm = Q[np.arange(len(idx)), best]
        dr = dm + agree * (Y - q_a) / pi_a
        bm = pd.Series(dr).groupby(d.match.values[idx]).indices
        dmg = pd.Series(dm - q_a).groupby(d.match.values[idx]).indices
        bs, bs_dm = [], []
        for bmm in BOOT[:200]:
            r = np.concatenate([bm[k] for k in bmm])
            bs.append(dr[r].mean() - Y[r].mean())
            bs_dm.append((dm - q_a)[r].mean())
        rows.append(dict(min_policy_prob=thr, agree_with_pros=agree.mean(), pros_actual=Y.mean(),
                         gain_direct=(dm - q_a).mean(), gain_direct_lo=np.quantile(bs_dm, .025),
                         gain_direct_hi=np.quantile(bs_dm, .975),
                         gain_dr=dr.mean() - Y.mean(), gain_dr_lo=np.quantile(bs, .025),
                         gain_dr_hi=np.quantile(bs, .975),
                         top_recommended=", ".join(f"{SHOT_NAMES[k]} {v:.0%}" for k, v in
                                                   pd.Series(best).value_counts(normalize=True).head(4).items())))
    t = pd.DataFrame(rows)
    t.round(4).to_csv(os.path.join(OUT, "greedy_policy.csv"), index=False)
    return t


# --------------------------------------------------------------------------- 6. example rally
def fig_rally_trace():
    r = d.groupby("rally_id").agg(n=("win", "size"), swing=("q_exec", lambda x: x.std()))
    clean = d.groupby("rally_id").shot.apply(lambda x: (x != "unknown").all())
    rid = r[(r.n.between(12, 22)) & clean].swing.idxmax()
    s = d[d.rally_id == rid].copy()
    names = sorted(s.hitter.unique())
    pA = names[0]
    # P(player A wins) from each stroke's hitter-view value, and after the last stroke the outcome
    pa = np.where(s.hitter == pA, s.q_exec, 1 - s.q_exec)  # value right after each shot lands
    fig, ax = plt.subplots(figsize=(10, 3.6))
    x = s.ball_round.values
    ax.plot(x, pa, "-", color=BLUE, lw=2)
    ax.scatter(x, pa, s=40, color=[BLUE if h == pA else ORANGE for h in s.hitter], zorder=3,
               edgecolor="white", lw=1.5)
    final = 1.0 if (s.win.values[-1] == 1) == (s.hitter.values[-1] == pA) else 0.0
    ax.plot([x[-1], x[-1] + 0.6], [pa[-1], final], ":", color=BLUE, lw=2)
    ax.set_xticks(x)
    for xi, yi, sh in zip(x, pa, s.shot):
        ax.text(xi, yi + 0.035, sh, rotation=60, fontsize=7, color=TEXT2, ha="left", va="bottom")
    ax.axhline(0.5, color=GRID, lw=1, zorder=0)
    ax.set_ylim(0, 1.25)
    ax.set_yticks([0, .25, .5, .75, 1])
    ax.set(xlabel="stroke", ylabel=f"P({pA} wins)\nafter each shot")
    other = [n for n in names if n != pA][0]
    ax.set_title(f"One rally: blue dots = {pA} hitting, orange = {other}; "
                 f"{'won' if final else 'lost'} by {pA}", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "rally_trace.png"), dpi=150)
    plt.close(fig)


def player_table():
    """Goal-4 teaser: who adds the most win probability per stroke, and with which shot family."""
    fam = {"smash": "attack", "half smash": "attack", "net kill": "attack", "drop": "touch",
           "passive drop": "touch", "net": "touch", "cross net": "touch", "clear": "lift/clear",
           "lift": "lift/clear", "long return": "lift/clear", "push": "drive/push", "drive": "drive/push",
           "back-court drive": "drive/push", "driven flight": "drive/push",
           "defensive return drive": "drive/push", "short return": "touch"}
    x = d[d.ball_round > 1].copy()
    x["fam"] = x.shot.map(fam)
    t = x.groupby("hitter").agg(strokes=("dv", "size"), matches=("match", "nunique"), dv=("dv", "mean"))
    f = x.pivot_table(index="hitter", columns="fam", values="dv", aggfunc="mean")
    t = t.join(f).query("strokes >= 1500").sort_values("dv", ascending=False)
    t.round(4).to_csv(os.path.join(OUT, "players.csv"))
    return t


def pressure_table():
    """Tight end of a game (a player on 18+ and the gap <= 2) vs the rest; CI = bootstrap over matches."""
    x = d.copy()
    x["tight"] = (np.maximum(x.score_hitter, x.score_opponent) >= 18) & ((x.score_hitter - x.score_opponent).abs() <= 2)
    rear = (x.hit_height == 1) & (x.c_dep * UNIT_M > 4.5)

    def stats(z):
        r = z.groupby("rally_id").agg(tight=("tight", "first"), L=("rally_len", "first"))
        zr = z[rear.loc[z.index]]
        out = {}
        for t in (False, True):
            out[(t, "rallies")] = (r.tight == t).sum()
            out[(t, "mean rally length")] = r.L[r.tight == t].mean()
            out[(t, "errors per stroke")] = z.error_now[z.tight == t].mean()
            out[(t, "winners per stroke")] = z.winner_now[z.tight == t].mean()
            out[(t, "smash share, rear-court overhead")] = (zr.shot[zr.tight == t] == "smash").mean()
        return pd.Series(out)
    base = stats(x)
    by = x.groupby("match").indices
    def resample(bm):
        parts = []
        for k, m in enumerate(bm):
            z = x.iloc[by[m]].copy()
            z["rally_id"] = z.rally_id + f"#{k}"  # a match drawn twice counts twice
            parts.append(z)
        return pd.concat(parts)
    bs = pd.DataFrame([stats(resample(bm)) for bm in BOOT[:150]])
    t = pd.DataFrame({"value": base, "lo": bs.quantile(0.025), "hi": bs.quantile(0.975)})
    t.round(4).to_csv(os.path.join(OUT, "pressure.csv"))
    return t


if __name__ == "__main__":
    fig_calibration()
    st = shot_table()
    print(st.round(3).to_string())
    ct = context_tables()
    print(ct[["context", "shot", "n", "share", "raw_win", "ends_winner", "ends_error", "model_Q", "aipw",
              "aipw_lo", "aipw_hi", "vs_first", "vs_first_lo", "vs_first_hi"]].round(3).to_string())
    fig_contexts(ct)
    fig_overhead_maps()
    fig_best_shot_map()
    fig_landing_maps()
    print(policy_eval().round(4).to_string())
    fig_rally_trace()
    print(player_table().round(3).to_string())
    print(pressure_table().round(4).to_string())
