"""Goal-5 evaluation: per-player gain of an adapter over the frozen shared model.

Protocol (5-fold CV by match on the 72 tuning matches, split A or B):
  for each outer fold k
    - the adapter is fit on the player's TRAINING matches (folds != k), using nested out-of-fold
      shared-model logits (P_inner[k]) so the residuals it learns are honest;
    - its penalty is picked by inner CV over the 4 training folds (never fold k);
    - it is scored on fold k with the outer shared model's logits (P_outer).
  gain per stroke = NLL(shared) - NLL(shared + offset). A player's gain = mean over all their
  held-out strokes (as hitter) across the 5 folds. Eligible players: >= 5 matches in the 72.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from scipy.special import logsumexp

from .adapt import nll_rows


def load_meta(split):
    from rallychain.eval.models import goal_table
    d = goal_table("g1", split)
    prev = d.groupby("rally_id", sort=False).y.shift(1).fillna(-1).astype(int) + 1  # 0 = none
    tgt = d[d.is_target]
    players = pd.Index(sorted(set(d.hitter) | set(d.opponent)))
    meta = {"hitter": players.get_indexer(tgt.hitter), "opponent": players.get_indexer(tgt.opponent),
            "match": tgt.match.to_numpy(), "prev": prev.loc[tgt.index].to_numpy(),
            "fold": tgt.fold.to_numpy(), "idx": tgt.index.to_numpy(),
            "rally_ord": d.groupby("match").rally_id.transform(lambda s: pd.factorize(s)[0]).loc[tgt.index].to_numpy()}
    n_matches = pd.concat([d[["match", "hitter"]].rename(columns={"hitter": "p"}),
                           d[["match", "opponent"]].rename(columns={"opponent": "p"})]).drop_duplicates().groupby("p").size()
    meta["players"] = players
    meta["n_matches"] = n_matches.reindex(players).to_numpy()
    return meta


def _sub(meta, m):
    return {k: (v[m] if isinstance(v, np.ndarray) and len(v) == len(m) else v) for k, v in meta.items()}


def logits(P):
    return np.log(np.clip(P, 1e-12, 1))


def select_params(make, grid, L_in, y, meta, k):
    """Pick adapter params by inner CV over training folds (fold != k). L_in = log P_inner[k]."""
    tr_folds = [f for f in range(5) if f != k]
    best, best_v = None, np.inf
    for prm in grid:
        tot, n = 0.0, 0
        for j in tr_folds:
            fit = (meta["fold"] != k) & (meta["fold"] != j)
            ev = meta["fold"] == j
            a = make(*prm).fit(L_in[fit], y[fit], _sub(meta, fit))
            tot += nll_rows(L_in[ev] + a.offset(_sub(meta, ev)), y[ev]).sum(); n += ev.sum()
        v = tot / n
        if v < best_v:
            best, best_v = prm, v
    return best


def run(make, grid, oof, meta, match_cap=None, seed=0, fixed=None):
    """Returns per-row arrays over all 5 outer folds: nll_shared, nll_tailored, chosen params.
    match_cap: if set, each player's adapter sees at most this many of their training matches
    (random subset), for the gain-vs-matches curve; params then fixed via `fixed`."""
    y, fold = oof["y"], meta["fold"]
    ns, nt = np.zeros(len(y)), np.zeros(len(y))
    seen = np.zeros(len(y), int); chosen = {}
    rng = np.random.default_rng(seed)
    for k in range(5):
        tr, te = fold != k, fold == k
        L_in, L_out = logits(oof["P_inner"][k]), logits(oof["P_outer"])
        prm = fixed if fixed is not None else select_params(make, grid, L_in, y, meta, k)
        chosen[k] = prm
        fit = tr.copy()
        if match_cap is not None:  # keep only `match_cap` training matches per hitter
            keep = np.zeros(len(y), bool)
            for p in np.unique(meta["hitter"][tr]):
                ms = np.unique(meta["match"][tr & (meta["hitter"] == p)])
                pick = rng.choice(ms, min(match_cap, len(ms)), replace=False)
                keep |= tr & (meta["hitter"] == p) & np.isin(meta["match"], pick)
            fit = keep
        a = make(*prm).fit(L_in[fit], y[fit], _sub(meta, fit))
        ns[te] = nll_rows(L_out[te], y[te])
        nt[te] = nll_rows(L_out[te] + a.offset(_sub(meta, te)), y[te])
        for p in np.unique(meta["hitter"][te]):
            seen[te & (meta["hitter"] == p)] = len(np.unique(meta["match"][fit & (meta["hitter"] == p)]))
    return ns, nt, seen, chosen


def summarize(ns, nt, meta, min_matches=5):
    g = ns - nt
    h = meta["hitter"]
    per = pd.DataFrame({"p": h, "g": g}).groupby("p").g.agg(["mean", "size"])
    per["n_matches"] = meta["n_matches"][per.index]
    per["name"] = meta["players"][per.index]
    el = per[per.n_matches >= min_matches]
    fold_gain = [float(g[meta["fold"] == f].mean()) for f in range(5)]
    fold_gain_el = [float(g[(meta["fold"] == f) & np.isin(h, el.index)].mean()) for f in range(5)]
    return {"overall": {"mean_nll_gain": float(el["mean"].mean()), "n_players": int(len(el)),
                        "frac_players_gain": float((el["mean"] > 0).mean()),
                        "worst_player_loss": float(max(0.0, -el["mean"].min())),
                        "row_gain_all": float(g.mean()), "row_gain_eligible": float(g[np.isin(h, el.index)].mean()),
                        "nll_shared": float(ns.mean()), "nll_tailored": float(nt.mean())},
            "per_fold": {"row_gain": fold_gain, "row_gain_eligible": fold_gain_el},
            "players": el.sort_values("n_matches", ascending=False)}


def online_offsets(L, y, meta, rows, lam, half_life=None, B=None):
    """Causal within-match adapter: for each row, a shrunk offset fitted on the SAME hitter's
    strokes in EARLIER rallies of the same match (their labels are known by then), on logits L.
    B (K, r): optional low-rank basis (offset = B z); half_life (rallies) down-weights older
    rallies. Warm-started Newton steps, one fit per (match, hitter, rally). Offsets for `rows`."""
    from .adapt import newton_bias
    off = np.zeros((len(y), L.shape[1]))
    h, m, r = meta["hitter"], meta["match"], meta["rally_ord"]
    for _, ix in pd.DataFrame({"m": m, "h": h, "i": np.arange(len(y))})[rows].groupby(["m", "h"]).i:
        ix = ix.to_numpy(); ro = r[ix]; z = None
        for rr in np.unique(ro):
            e = ix[ro < rr]
            if len(e) == 0:
                continue
            w = None if half_life is None else 0.5 ** ((rr - r[e]) / half_life)
            z = newton_bias(L[e], y[e], lam, z, w, B)
            off[ix[ro == rr]] = z if B is None else B @ z
    return off


def online_full(L, y, meta, rows, lam, lam_ctx=None, half_life=None):
    """Online hitter offset (lam), plus optionally a second online offset per (hitter, previous
    shot type) on top of it (lam_ctx), shrunk toward the hitter offset."""
    off = online_offsets(L, y, meta, rows, lam, half_life)
    if lam_ctx is not None:
        m2 = dict(meta); m2["hitter"] = meta["hitter"] * 100 + meta["prev"]
        off = off + online_offsets(L + off, y, m2, rows, lam_ctx, half_life)
    return off


def run_online(oof, meta, grid):
    """Online adapter: params picked by inner CV on the training folds (nested logits, never fold k),
    then applied causally to fold k with the outer shared model. Returns per-row shared and
    tailored NLL, tailored probabilities, chosen params per fold."""
    y, fold = oof["y"], meta["fold"]
    ns, nt = np.zeros(len(y)), np.zeros(len(y)); Pt = np.zeros_like(oof["P_outer"]); chosen = {}
    L_out = logits(oof["P_outer"])
    for k in range(5):
        L_in = logits(oof["P_inner"][k])
        tr, te = fold != k, fold == k
        v = {prm: nll_rows(L_in[tr] + online_full(L_in, y, meta, tr, *prm)[tr], y[tr]).mean() for prm in grid}
        prm = min(v, key=v.get); chosen[k] = prm
        Lt = L_out[te] + online_full(L_out, y, meta, te, *prm)[te]
        ns[te] = nll_rows(L_out[te], y[te]); nt[te] = nll_rows(Lt, y[te])
        Pt[te] = np.exp(Lt - logsumexp(Lt, 1, keepdims=True))
    return ns, nt, Pt, chosen
