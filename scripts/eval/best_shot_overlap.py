"""Best-shot sanity check from the Dec 20 literature review ("Should They Shoot", 2611.41124):
doubly-robust (DR) off-policy gains over-reward rare actions when overlap is low. This scores the
greedy best-shot policy on the 72 tuning matches (split A, out-of-fold) three ways:

  1. as before (Dec 14): argmax_a Q(s,a) among shots with pi(a|s) >= thr, pi clipped at 0.02
  2. overlap-filtered: only states where the recommended shot has 5% <= pi(best|s) <= 95%,
     pi clipped at 0.05; gain measured on those states only
  3. placebo: a RANDOM shot among the same allowed set. A sound estimator gives ~0 (or < 0) here;
     a clearly positive placebo gain means the estimator itself is biased upward.
Also the recommended-vs-pro shot mix (how much more often the policy plays each shot than pros).

    python scripts/eval/best_shot_overlap.py        # ~3 min, writes results/value/overlap_check.csv
"""
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.chdir(ROOT)
from run_value import P as VP, PI as PIP  # noqa: E402
from rallychain.data import N_TYPES  # noqa: E402
from rallychain.eval.models import goal_table  # noqa: E402
from rallychain.splits import assert_no_canary, assert_no_test  # noqa: E402
from rallychain.value import ACTION, SHOT_NAMES, STATE, design  # noqa: E402

d = goal_table("g2", "A")
assert_no_test(d.match); assert_no_canary(d.match)
y = d.win.to_numpy().astype(float)
Xq, Xs = design(d, STATE + ACTION), design(d, STATE)
known = (d.y < N_TYPES).to_numpy()
QCF = np.zeros((len(d), N_TYPES)); PI = np.zeros((len(d), N_TYPES))
for f in range(5):
    tr, te = (d.fold != f).to_numpy(), (d.fold == f).to_numpy()
    M = lgb.LGBMClassifier(**VP, random_state=0).fit(Xq[tr], y[tr])
    Xt = Xq[te].copy()
    for a in range(N_TYPES):
        Xt["shot_id"] = pd.Categorical(np.full(te.sum(), a), categories=Xq.shot_id.cat.categories)
        QCF[te, a] = M.predict_proba(Xt)[:, 1]
    Mp = lgb.LGBMClassifier(**PIP, random_state=0).fit(Xs[tr & known], d.y.to_numpy()[tr & known])
    PI[np.ix_(te, Mp.classes_)] = Mp.predict_proba(Xs[te])
    print("fold", f, flush=True)

m = known & (d.ball_round > 1).to_numpy()
idx = np.flatnonzero(m)
Q, Pi, A, Y = QCF[idx], PI[idx], d.y.to_numpy()[idx], y[idx]
mt = d.match.to_numpy()[idx]
rng = np.random.default_rng(0)
mats = np.unique(mt)
groups = pd.Series(np.arange(len(idx))).groupby(mt).indices
BOOT = [np.concatenate([groups[k] for k in rng.choice(mats, len(mats))]) for _ in range(300)]


def dr_gain(best, sel, clip):
    pa = np.clip(Pi[np.arange(len(idx)), best], clip, None)
    q_best, q_act = Q[np.arange(len(idx)), best], Q[np.arange(len(idx)), A]
    dr = q_best + (best == A) * (Y - q_best) / pa
    dm_gain = q_best - q_act
    g = (dr - Y)
    s = np.flatnonzero(sel)
    bs = []
    for r in BOOT:
        r = r[sel[r]]
        bs.append(g[r].mean())
    return dict(states=sel.mean(), agree=(best == A)[s].mean(), gain_direct=dm_gain[s].mean(),
                gain_dr=g[s].mean(), lo=np.quantile(bs, .025), hi=np.quantile(bs, .975))


rows, mixes = [], {}
for thr in [0.1, 0.05]:
    allowed = Pi >= thr
    best = np.where(allowed, Q, -np.inf).argmax(1)
    pb = Pi[np.arange(len(idx)), best]
    rows.append(dict(check="greedy, as Dec 14", min_pi=thr, **dr_gain(best, np.ones(len(idx), bool), 0.02)))
    ov = (pb >= 0.05) & (pb <= 0.95)
    rows.append(dict(check="greedy, overlap 5-95% + clip .05", min_pi=thr, **dr_gain(best, ov, 0.05)))
    w = allowed / allowed.sum(1, keepdims=True)
    rnd = np.array([rng.choice(N_TYPES, p=w[i]) for i in range(len(idx))])
    rows.append(dict(check="placebo: random allowed shot", min_pi=thr, **dr_gain(rnd, np.ones(len(idx), bool), 0.02)))
    pr = Pi[np.arange(len(idx)), rnd]
    rows.append(dict(check="placebo, overlap 5-95% + clip .05", min_pi=thr,
                     **dr_gain(rnd, (pr >= 0.05) & (pr <= 0.95), 0.05)))
    mixes[thr] = pd.DataFrame({"recommended": pd.Series(best).value_counts(normalize=True),
                               "pros": pd.Series(A).value_counts(normalize=True)}).fillna(0)

t = pd.DataFrame(rows)
os.makedirs("results/value", exist_ok=True)
t.round(4).to_csv("results/value/overlap_check.csv", index=False)
print(t.round(4).to_string())
mx = mixes[0.05]
mx.index = [SHOT_NAMES[i] for i in mx.index]
mx["ratio"] = mx.recommended / mx.pros.replace(0, np.nan)
mx = mx.sort_values("recommended", ascending=False)
mx.round(3).to_csv("results/value/overlap_mix.csv")
print(mx.round(3).head(10).to_string())
