"""One scorer per goal (G1-G6). Each takes predictions plus a fold id per row and returns

    {"overall": {metric: value}, "per_fold": {metric: [v_fold0, ..., v_fold4]}}

so the accept rule can pair folds. Goals without a model yet (G3, G5, G6) have a working
scorer with the interface the future model must fill, and a tiny synthetic self-test
(scripts/eval/selftest.py) so the scorer itself is checked before any model exists.
Primary metric and gates per goal live in spec.json.
"""
from __future__ import annotations

import json
import os

import numpy as np

SPEC_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "spec.json")


def spec() -> dict:
    with open(SPEC_PATH) as f:
        return json.load(f)


# ---------- shared helpers ----------

def _per_fold(fn, fold, n_folds=None, **arrays):
    folds = sorted(np.unique(fold)) if n_folds is None else range(n_folds)
    out = {}
    for f in folds:
        m = fold == f
        r = fn(**{k: v[m] for k, v in arrays.items()})
        for k, v in r.items():
            out.setdefault(k, []).append(v)
    return out


def multiclass_ece(P, y, n_bins=15):
    conf = P.max(1); acc = P.argmax(1) == y
    b = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    return float(sum((b == i).mean() * abs(acc[b == i].mean() - conf[b == i].mean())
                     for i in range(n_bins) if (b == i).any()))


def binary_ece(p, y, n_bins=10):
    b = np.minimum((p * n_bins).astype(int), n_bins - 1)
    return float(sum((b == i).mean() * abs(y[b == i].mean() - p[b == i].mean())
                     for i in range(n_bins) if (b == i).any()))


def auc(p, y):
    """Rank AUC (Mann-Whitney) without sklearn, ties averaged."""
    from scipy.stats import rankdata
    r = rankdata(p); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


# ---------- G1 next shot ----------

def _g1(P, y, land_err_m=None):
    P = np.clip(P, 1e-12, 1); P = P / P.sum(1, keepdims=True)
    order = np.argsort(-P, 1)
    r = {"n": int(len(y)),
         "nll": float(-np.log(P[np.arange(len(y)), y]).mean()),
         "top1": float((order[:, 0] == y).mean()),
         "top3": float((order[:, :3] == y[:, None]).any(1).mean()),
         "ece": multiclass_ece(P, y)}
    if land_err_m is not None and np.isfinite(land_err_m).any():
        r["landing_median_m"] = float(np.nanmedian(land_err_m))
    return r


def score_g1(P, y, fold, land_err_m=None):
    """P (N,18) type probabilities, y (N,) true type, fold (N,). land_err_m (N,) optional:
    distance in metres from the predicted landing point to the true one (NaN if unknown)."""
    kw = dict(P=P, y=y) if land_err_m is None else dict(P=P, y=y, land_err_m=land_err_m)
    return {"overall": _g1(**kw), "per_fold": _per_fold(_g1, fold, **kw)}


# ---------- G1b rally end (outcome of a shot) ----------

def _g1b(P, y):
    P = np.clip(P, 1e-12, 1); P = P / P.sum(1, keepdims=True)
    end = (y > 0).astype(float); pend = 1 - P[:, 0]
    return {"n": int(len(y)),
            "logloss": float(-np.log(P[np.arange(len(y)), y]).mean()),
            "ece": multiclass_ece(P, y),
            "end_ece": binary_ece(pend, end),
            "end_auc": auc(pend, end),
            "end_logloss": float(-(end * np.log(np.clip(pend, 1e-6, 1)) + (1 - end) * np.log(np.clip(1 - pend, 1e-6, 1))).mean())}


def score_g1b(P, y, fold):
    """P (N,4) over continue / winner / out / net, y (N,) true outcome, fold (N,)."""
    return {"overall": _g1b(P, y), "per_fold": _per_fold(_g1b, fold, P=P, y=y)}


# ---------- G2 rally win probability ----------

def _g2(p, y):
    q = np.clip(p, 1e-4, 1 - 1e-4)
    return {"n": int(len(y)),
            "logloss": float(-(y * np.log(q) + (1 - y) * np.log(1 - q)).mean()),
            "brier": float(((p - y) ** 2).mean()),
            "auc": auc(p, y),
            "ece": binary_ece(p, y)}


def score_g2(p, y, fold, to_end=None, dr_gain=None):
    """p (N,) P(this stroke's hitter wins the rally), y (N,) 1 if they did, fold (N,).
    to_end (optional) strokes until rally end, for the >= 2-from-end AUC diagnostic.
    dr_gain (optional) {"pts": x, "ci": [lo, hi]} from an off-policy evaluation of the best-shot policy."""
    out = {"overall": _g2(p, y), "per_fold": _per_fold(_g2, fold, p=p, y=y)}
    if to_end is not None:
        m = to_end >= 2
        out["overall"]["auc_2plus_from_end"] = auc(p[m], y[m])
    if dr_gain is not None:
        out["overall"]["dr_gain_pts"] = dr_gain["pts"] if dr_gain["ci"][0] > 0 else 0.0
        out["overall"]["dr_gain_ci"] = dr_gain["ci"]
    return out


# ---------- G3 rally simulator (stub: no simulator yet) ----------

def score_g3(logp_real, fold, real_stats=None, sim_stats=None, disc_auc=None, plan_gain_pts=None):
    """Interface for the simulator.
    logp_real (N,) log-likelihood the simulator gives each real held-out event (the next stroke's
        type, or the rally-end event: winner / error / out), fold (N,).
    real_stats / sim_stats: {"rally_len_mean": .., "shot_mix": {type: frac}, "error_rate": ..} as
        fractions/means on held-out matches vs simulated rallies from the same starting states.
    disc_auc: AUC of a classifier telling real from simulated rallies (want <= 0.60).
    plan_gain_pts: P(win) gain of the planner's policy over the behaviour policy, in the simulator."""
    def _f(lp):
        return {"n": int(len(lp)), "sim_nll": float(-lp.mean())}
    out = {"overall": _f(logp_real), "per_fold": _per_fold(_f, fold, lp=logp_real)}
    if real_stats and sim_stats:
        gaps = [abs(real_stats["rally_len_mean"] - sim_stats["rally_len_mean"]) / max(real_stats["rally_len_mean"], 1e-9) * 100,
                abs(real_stats["error_rate"] - sim_stats["error_rate"]) * 100]
        gaps += [abs(v - sim_stats["shot_mix"].get(k, 0)) * 100 for k, v in real_stats["shot_mix"].items()]
        out["overall"]["max_stat_gap_pts"] = float(max(gaps))
    if disc_auc is not None:
        out["overall"]["real_vs_sim_auc"] = float(disc_auc)
    if plan_gain_pts is not None:
        out["overall"]["plan_gain_pts"] = float(plan_gain_pts)
    return out


# ---------- G4 playstyles ----------

def score_g4(prof_a, prof_b, players, clusters_a=None, clusters_b=None):
    """prof_a / prof_b (n_players, d): each player's profile from two disjoint halves of their
    matches (same player order). clusters_a / _b (optional) style-cluster labels per half.
    No folds here: the unit is the player, the split is by match half."""
    from scipy.stats import pearsonr
    za = (prof_a - prof_a.mean(0)) / (prof_a.std(0) + 1e-9)
    zb = (prof_b - prof_a.mean(0)) / (prof_a.std(0) + 1e-9)
    r = [pearsonr(za[:, j], zb[:, j])[0] for j in range(za.shape[1]) if za[:, j].std() > 0 and zb[:, j].std() > 0]
    D = ((za[:, None, :] - zb[None, :, :]) ** 2).sum(-1)  # player i half A vs every player's half B
    own = np.diag(D)[:, None]
    lt = (D < own - 1e-12).sum(1)  # players strictly closer than the true match
    eq = (np.abs(D - own) <= 1e-12).sum(1) - 1  # ties are broken at random (expected hit), never free wins
    top5 = np.clip((5 - lt) / (eq + 1), 0, 1)
    o = {"n": int(len(players)), "split_half_r": float(np.median(r)), "reid_top5": float(top5.mean())}
    if clusters_a is not None:
        from sklearn.metrics import adjusted_rand_score
        o["ari"] = float(adjusted_rand_score(clusters_a, clusters_b))
    return {"overall": o, "per_fold": {}}


# ---------- G5 tailoring (stub: no adapter yet) ----------

def score_g5(nll_shared, nll_tailored, player, n_train_matches, fold=None, min_matches=5):
    """Per held-out target stroke: NLL under the shared model and under the player-tailored one,
    the player whose shot it is, and how many of that player's matches the adapter saw.
    Gain = shared - tailored (positive = tailoring helps)."""
    g = nll_shared - nll_tailored
    players = np.unique(player)
    per = {p: (g[player == p].mean(), n_train_matches[player == p].max()) for p in players}
    elig = [p for p, (_, n) in per.items() if n >= min_matches]
    gains = np.array([per[p][0] for p in elig]) if elig else np.array([np.nan])
    o = {"n_players": len(elig), "mean_nll_gain": float(np.nanmean(gains)),
         "frac_players_gain": float(np.mean(gains > 0)) if elig else float("nan"),
         "worst_player_loss": float(max(0.0, -np.nanmin(gains)))}
    o["gain_vs_matches"] = {int(k): float(np.mean([per[p][0] for p in players if per[p][1] == k]))
                            for k in (1, 2, 4, 8) if any(per[p][1] == k for p in players)}
    out = {"overall": o, "per_fold": {}}
    if fold is not None:
        out["per_fold"] = _per_fold(lambda gg: {"mean_nll_gain": float(gg.mean())}, fold, gg=g)
    return out


# ---------- G6 computer vision ----------

def match_strokes(pred_frames, gold_frames, tol):
    """Greedy one-to-one matching of predicted to gold hit frames within +-tol frames, nearest first."""
    pairs = sorted((abs(p - g), i, j) for i, p in enumerate(pred_frames) for j, g in enumerate(gold_frames)
                   if abs(p - g) <= tol)
    used_p, used_g, out = set(), set(), []
    for _, i, j in pairs:
        if i not in used_p and j not in used_g:
            used_p.add(i); used_g.add(j); out.append((i, j))
    return out


def score_g6(pred, gold, tol=3):
    """pred / gold: lists of per-rally stroke lists, each stroke {"frame", "hitter", "type"},
    plus a "fold" key per rally list item (rally dict {"fold": f, "strokes": [...]}).
    A predicted stroke counts as a true positive only if it matches a gold stroke in time
    (+-tol frames) AND hitter AND type. Also reports hit-only F1 and hitter / type accuracy on
    time-matched strokes."""
    def _f(rallies_p, rallies_g):
        tp = tp_hit = hit_ok = type_ok = n_p = n_g = 0
        for rp, rg in zip(rallies_p, rallies_g):
            sp, sg = rp["strokes"], rg["strokes"]
            n_p += len(sp); n_g += len(sg)
            m = match_strokes([s["frame"] for s in sp], [s["frame"] for s in sg], tol)
            tp_hit += len(m)
            for i, j in m:
                h = sp[i]["hitter"] == sg[j]["hitter"]; t = sp[i]["type"] == sg[j]["type"]
                hit_ok += h; type_ok += t; tp += h and t
        f1 = lambda k: 2 * k / (n_p + n_g) if n_p + n_g else float("nan")  # noqa: E731
        return {"n_gold": n_g, "stroke_f1": f1(tp), "hit_f1": f1(tp_hit),
                "hitter_acc": hit_ok / max(tp_hit, 1), "type_acc": type_ok / max(tp_hit, 1)}
    out = {"overall": _f(pred, gold), "per_fold": {}}
    folds = sorted({r["fold"] for r in gold})
    for f in folds:
        idx = [i for i, r in enumerate(gold) if r["fold"] == f]
        for k, v in _f([pred[i] for i in idx], [gold[i] for i in idx]).items():
            out["per_fold"].setdefault(k, []).append(v)
    return out



# ---------- G1 calls (shot group x direction, mel Dec 21) ----------

def _g1call(Pc, yc, P_area=None, y_area=None):
    from rallychain.calls import D
    Pc = np.clip(Pc, 1e-12, 1); Pc = Pc / Pc.sum(1, keepdims=True)
    n = len(yc); r_ = np.arange(n)
    order = np.argsort(-Pc, 1)
    Pg = Pc.reshape(n, -1, D).sum(2); yg = yc // D
    nll = float(-np.log(Pc[r_, yc]).mean()); nll_shot = float(-np.log(Pg[r_, yg]).mean())
    r = {"n": int(n), "nll": nll, "top1": float((order[:, 0] == yc).mean()),
         "top3": float((order[:, :3] == yc[:, None]).any(1).mean()), "ece": multiclass_ece(Pc, yc),
         "nll_shot": nll_shot, "nll_dir": nll - nll_shot,
         "top1_shot": float((Pg.argmax(1) == yg).mean()),
         # direction right given the shot group was right (top call's direction vs truth)
         "top1_dir_given_shot": float(((order[:, 0] % D) == (yc % D))[Pg.argmax(1) == yg].mean())}
    if P_area is not None:
        ok = y_area >= 0
        Pa = np.clip(P_area[ok], 1e-12, 1); Pa = Pa / Pa.sum(1, keepdims=True); ya = y_area[ok]
        r["area_top1"] = float((Pa.argmax(1) == ya).mean())
        r["area_nll"] = float(-np.log(Pa[np.arange(len(ya)), ya]).mean())
    return r


def score_g1call(Pc, yc, fold, P_area=None, y_area=None):
    """Pc (N, groups*3) call probabilities, yc (N,) true call id (rallychain/calls.py). Rows with an
    unknown landing (yc < 0) are dropped. P_area (N,9) / y_area optional: the 3x3 receiving area."""
    ok = yc >= 0
    kw = dict(Pc=Pc[ok], yc=yc[ok])
    if P_area is not None:
        kw.update(P_area=P_area[ok], y_area=y_area[ok])
    return {"overall": _g1call(**kw), "per_fold": _per_fold(_g1call, fold[ok], **kw)}


SCORERS = {"g1call": score_g1call, "g1": score_g1, "g1b": score_g1b, "g2": score_g2, "g3": score_g3, "g4": score_g4, "g5": score_g5, "g6": score_g6}


# ---------- gates ----------

def check_gates(goal: str, overall: dict, extra: dict | None = None) -> list[dict]:
    """Compare overall metrics (plus extra, e.g. folds_better_than_ref) with the goal's gates.
    A metric the run did not produce reports pass=None (not measured), never a silent pass."""
    vals = dict(overall, **(extra or {}))
    out = []
    for g in spec()["goals"][goal]["gates"]:
        v = vals.get(g["metric"])
        ok = None if v is None or (isinstance(v, float) and np.isnan(v)) else \
            (v >= g["value"] if g["op"] == ">=" else v <= g["value"])
        out.append({"metric": g["metric"], "op": g["op"], "gate": g["value"], "value": v, "pass": ok})
    return out
