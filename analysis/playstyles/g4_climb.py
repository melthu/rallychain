"""G4 playstyle climb: score candidate profile definitions with the spec G4 scorer.

Protocol (72 tuning matches only; canary and test never loaded here):
  * eligible players = hitters with >= MIN_MATCHES tuning matches.
  * one repeat = each eligible player's matches shuffled and cut into two disjoint halves;
    a profile is computed from each half; rallychain.eval.scorers.score_g4 gives
    split_half_r (median per-feature r), reid_top5 (half A vs every player's half B) and ARI
    (Ward k=4 on each half's z-scored profiles).
  * R repeats with fixed seeds, identical across candidates, so candidates are compared pairwise.
Extra diagnostics: reid_top1, mean rank, chance level.

Settings (env):
  G4_UNIT=match|event   halves disjoint by match (spec) or by tournament (stricter; default match)
  G4_DECONF=1|0         residualise every profile feature on gender, mean year and dataset share of
                        the half (identity-free); default 1. Without it, a profile of ONLY those three
                        facts ("ctrl_gender_year") re-identifies 68% of players: the raw gates reward era.
  G4_REPEATS (100), G4_MIN_MATCHES (2), G4_INCUMBENT (paired per-player gain vs this profile).
  A name "<profile>@diag" scores re-ID with per-feature weights 1/within-player variance, learned on
  other players only (4 player folds).

Usage: python analysis/playstyles/g4_climb.py [profile[@diag] ...]   (default: all registered)
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from rallychain.data import SHOT_TYPES, WOMEN  # noqa: E402
from rallychain.eval import ledger  # noqa: E402
from rallychain.eval.scorers import score_g4  # noqa: E402
from rallychain.tasks import dev_strokes  # noqa: E402

MIN_MATCHES = int(os.environ.get("G4_MIN_MATCHES", 2))
R = int(os.environ.get("G4_REPEATS", 100))
U = 0.0203  # metres per court unit


# ---------------------------------------------------------------- stroke features

def prepare() -> pd.DataFrame:
    d = dev_strokes()
    hy = d.hit_cy.where(d.hit_cy.notna(), d.player_location_cy)
    hx = d.hit_cx.where(d.hit_cx.notna(), d.player_location_cx)
    d["depth"] = (hy - 480).abs() * U
    d["zone"] = pd.cut(d.depth, [-1, 2.2, 4.4, 99], labels=["front", "mid", "back"]).astype(str)
    lane = lambda x: pd.cut(x, [-999, 125, 225, 999], labels=[0, 1, 2]).astype(float)
    hl, ll = lane(hx), lane(d.landing_cx)
    d["cross"] = np.where(hl.isna() | ll.isna() | (hl == 1) | (ll == 1), np.nan, (hl != ll).astype(float))
    d["land_depth"] = (d.landing_cy - 480).abs() * U
    d["land_lane"] = ll
    d["backhand"] = d.backhand.fillna(0)
    d["aroundhead"] = d.aroundhead.fillna(0)
    g = d.groupby("rally_id")
    d["rlen"] = g.ball_round.transform("max")
    d["is_last"] = d.ball_round == d.rlen
    last = d[d.is_last].drop_duplicates("rally_id", keep="last").set_index("rally_id")
    win_name = pd.Series(np.where(last.getpoint_player == "A", last.name_A,
                                  np.where(last.getpoint_player == "B", last.name_B, None)), index=last.index)
    d["hitter_wins"] = (d.rally_id.map(win_name) == d.hitter).astype(float)
    d["ending"] = np.where(~d.is_last, "", np.where(d.hitter_wins == 1, "winner", "error"))
    d["prev1"] = g.shot.shift(1).fillna("START")
    d["women"] = d.hitter.isin(WOMEN)
    # event = tournament (matches within 8 days of each other)
    dates = pd.read_csv(os.path.join(ROOT, "splits", "folds.csv")).set_index("match").date
    ev = d.drop_duplicates("match")[["match"]].assign(date=lambda x: pd.to_datetime(x.match.map(dates))).sort_values("date")
    ev["event"] = (ev.date.diff().dt.days.fillna(99) > 8).cumsum()
    d["event"] = d.match.map(ev.set_index("match").event)
    # time: fps per match from (frame_num, clock time); seconds since the previous stroke
    sec = pd.to_timedelta(d.time.astype(str), errors="coerce").dt.total_seconds()
    fps = {}
    for m, g in d.assign(sec=sec).dropna(subset=["sec", "frame_num"]).groupby("match"):
        fps[m] = np.polyfit(g.sec, g.frame_num, 1)[0] if g.sec.nunique() > 10 else 30.0
    d["fps"] = d.match.map(fps).clip(20, 70)
    g = d.groupby("rally_id")
    d["dt_in"] = (d.frame_num - g.frame_num.shift(1)) / d.fps       # time the opponent's shot took to reach me
    d["dt_out"] = (g.frame_num.shift(-1) - d.frame_num) / d.fps      # time my shot took to reach the opponent
    nx, ny = g.player_location_cx.shift(-1), g.player_location_cy.shift(-1)
    hx2 = d.hit_cx.fillna(d.player_location_cx); hy2 = d.hit_cy.fillna(d.player_location_cy)
    dist = np.hypot((nx - hx2) * 6.1 / 300, (ny - hy2) * U)
    d["speed_out"] = (dist / d.dt_out).where((d.dt_out > 0.15) & (d.dt_out < 4))
    # hitter-frame lateral position (+ = hitter's right, facing the net)
    side = np.where(d.player_location_cy > 480, 1.0, -1.0)
    d["lat"] = (d.player_location_cx - 175) * 6.1 / 300 * side
    d["stand_depth"] = (d.player_location_cy - 480).abs() * U
    # where the hitter stands while the OPPONENT hits (= base position): opponent_location of next stroke rows
    d["base_depth"] = (d.opponent_location_cy - 480).abs() * U  # on the opponent's strokes; mapped below
    d["base_lat"] = (d.opponent_location_cx - 175) * 6.1 / 300 * np.where(d.opponent_location_cy > 480, 1.0, -1.0)
    d["my_base_depth"] = g.base_depth.shift(-1)
    d["my_base_lat"] = g.base_lat.shift(-1)
    # match-relative versions (minus the match median over BOTH players): removes hall, shuttle,
    # camera-rate and other match-level conditions, keeps how the player differs from the opponent
    fam_all = d.shot.map(INV)
    for c in ["dt_in", "my_base_depth", "my_base_lat", "stand_depth"]:
        d[c + "_rel"] = d[c] - d.groupby(["match", "zone"])[c].transform("median")
    d["speed_out_rel"] = d.speed_out - d.groupby(["match", fam_all]).speed_out.transform("median")
    # leave-player-out situation model: P(family | incoming family, hitter zone, receive?) from counts of
    # every OTHER hitter (the player's own strokes are subtracted, so nothing about them leaks in).
    k = d[(d.shot != "unknown") & (d.ball_round > 1)]
    cell = k.prev1.map(INV).fillna("START") + "|" + k.zone + "|" + (k.ball_round == 2).astype(str)
    fam = k.shot.map(INV)
    tot = pd.crosstab(cell, fam).reindex(columns=FAMS, fill_value=0)
    per = pd.crosstab([k.hitter, cell], fam).reindex(columns=FAMS, fill_value=0)
    own = per.reindex(pd.MultiIndex.from_arrays([k.hitter, cell])).to_numpy()
    lopo = tot.reindex(cell).to_numpy() - own + 0.5
    lopo = lopo / lopo.sum(1, keepdims=True)
    d["has_lp"] = False
    d.loc[k.index, "has_lp"] = True
    for j, f in enumerate(FAMS):
        d[f"lexp:{f}"] = np.nan
        d.loc[k.index, f"lexp:{f}"] = lopo[:, j]
        d[f"obs:{f}"] = (d.shot.map(INV) == f).astype(float)
    return d


FAM = {"smash": ["smash"], "half smash": ["half smash"], "drop": ["drop", "passive drop"], "clear": ["clear"],
       "net": ["net", "cross net", "short return"], "push/kill": ["push", "net kill"], "lift": ["lift", "long return"],
       "drive": ["drive", "driven flight", "back-court drive", "defensive return drive"],
       "serve": ["short service", "long service"]}
INV = {s: f for f, ss in FAM.items() for s in ss}
FAMS = [f for f in FAM if f != "serve"]


# ---------------------------------------------------------------- profile definitions
# Each takes (strokes of one player in one half, tour table for shrinkage) and returns a dict.

def _share(s: pd.Series, cats, prior=None, tau=0.0):
    v = s.value_counts()
    n = len(s)
    out = {}
    for c in cats:
        k = v.get(c, 0)
        p0 = 0.0 if prior is None else prior.get(c, 0)
        out[c] = (k + tau * p0) / (n + tau) if n + tau > 0 else p0
    return out


def p_style11(s, tour, tau=0.0):
    """Baseline: the 11 Dec-14 style measures (reliab.py)."""
    k = s[s.shot != "unknown"]
    b = k[(k.zone == "back") & ~k.shot.str.contains("service")].shot.value_counts(normalize=True)
    f = k[(k.zone == "front") & k.prev1.isin(["net", "cross net", "short return"])].shot.value_counts(normalize=True)
    sd = k.cross.dropna()
    return dict(smash=b.get("smash", 0), half_smash=b.get("half smash", 0),
                drop=b.get("drop", 0) + b.get("passive drop", 0), clear=b.get("clear", 0),
                net_reply=f.get("net", 0) + f.get("cross net", 0), push_kill=f.get("push", 0) + f.get("net kill", 0),
                lift_reply=f.get("lift", 0), cross=sd.mean() if len(sd) else np.nan,
                errors=100 * (k.ending == "error").mean(), winners=100 * (k.ending == "winner").mean(),
                short_serve=(k[k.ball_round == 1].shot == "short service").mean())


def _zone_mix(k, tour, tau):
    o = {}
    for z in ["back", "mid", "front"]:
        sz = k[(k.zone == z) & (k.ball_round > 1)]
        pr = tour["zone_mix"][z] if tour else None
        for c, v in _share(sz.shot.map(INV), FAMS, pr, tau).items():
            o[f"{z}:{c}"] = v
    return o


def _ctx_mix(k, tour, tau):
    """Reply family given the incoming shot family."""
    o = {}
    inc = k.prev1.map(INV)
    for f_in in ["smash", "drop", "clear", "net", "push/kill", "lift", "drive", "serve"]:
        sz = k[inc == f_in]
        pr = tour["ctx"][f_in] if tour else None
        for c, v in _share(sz.shot.map(INV), FAMS, pr, tau).items():
            o[f"after {f_in}:{c}"] = v
    return o


def _placement(k, tour, tau):
    o = {}
    for z in ["back", "mid", "front"]:
        sz = k[(k.zone == z) & (k.ball_round > 1)]
        x = sz.cross.dropna()
        p0 = tour["cross"][z] if tour else 0
        o[f"cross {z}"] = (x.sum() + tau * p0) / (len(x) + tau) if len(x) + tau else p0
        x = sz.land_depth.dropna()
        p0 = tour["land_depth"][z] if tour else 0
        o[f"land depth {z}"] = (x.sum() + tau * p0) / (len(x) + tau) if len(x) + tau else p0
    for c in ["backhand", "aroundhead"]:
        x = k[c]
        p0 = tour[c] if tour else 0
        o[c] = (x.sum() + tau * p0) / (len(x) + tau)
    hh = k.hit_height.dropna()
    o["hit high"] = (hh == 1).mean() if len(hh) else np.nan
    return o


def _tempo_pos(k, tour, tau):
    o = {}
    kk = k[k.ball_round > 1]
    for z in ["back", "front"]:
        x = kk[kk.zone == z]
        o[f"dt_in {z}"] = x.dt_in[(x.dt_in > .15) & (x.dt_in < 4)].median()
    for f in ["smash", "clear", "drive", "drop", "lift"]:
        x = kk[kk.shot.map(INV) == f].speed_out.dropna()
        o[f"speed {f}"] = x.median() if len(x) >= 5 else np.nan
    o["base depth"] = k.my_base_depth.median()
    o["base lat"] = k.my_base_lat.median()
    o["stand depth back"] = kk[kk.zone == "back"].stand_depth.median()
    l, r = kk[kk.lat < -0.8], kk[kk.lat > 0.8]
    o["bh left-right"] = (l.backhand.mean() if len(l) else np.nan) - (r.backhand.mean() if len(r) else np.nan)
    o["aroundhead left-right"] = (l.aroundhead.mean() if len(l) else np.nan) - (r.aroundhead.mean() if len(r) else np.nan)
    return o


def _tempo_rel(k, tour, tau):
    k = k.copy()
    for c in ["dt_in", "my_base_depth", "my_base_lat", "stand_depth", "speed_out"]:
        k[c] = k[c + "_rel"]
    o = _tempo_pos(k, tour, tau)
    return {f"rel {a}": b for a, b in o.items()}


def _outcomes(k, tour, tau):
    o = {}
    for e in ["error", "winner"]:
        p0 = tour[e] if tour else 0
        o[e] = ((k.ending == e).sum() + tau * p0) / (len(k) + tau)
    sv = k[k.ball_round == 1]
    o["short serve"] = (sv.shot == "short service").mean() if len(sv) else np.nan
    o["rally len"] = k.drop_duplicates("rally_id").rlen.mean()
    return o


def _lresid(k, tour, tau):
    k = k[k.has_lp]
    o = {}
    for z in ["back", "mid", "front"]:
        kk = k[k.zone == z]
        R = kk[[f"obs:{f}" for f in FAMS]].to_numpy() - kk[[f"lexp:{f}" for f in FAMS]].to_numpy()
        v = R.sum(0) / (len(kk) + tau) if len(kk) + tau > 0 else np.zeros(len(FAMS))
        for f, x in zip(FAMS, v):
            o[f"{z} lres:{f}"] = x
    return o


def make(parts, tau=0.0):
    def f(s, tour):
        k = s[s.shot != "unknown"]
        o = {}
        for p in parts:
            o.update(p(k, tour, tau))
        return o
    f.__name__ = "+".join(p.__name__.strip("_") for p in parts) + (f"|tau{tau:g}" if tau else "")
    return f


def tour_table(d: pd.DataFrame) -> dict:
    k = d[d.shot != "unknown"]
    fam = k.shot.map(INV)
    t = {"zone_mix": {}, "ctx": {}, "cross": {}, "land_depth": {}}
    for z in ["back", "mid", "front"]:
        m = (k.zone == z) & (k.ball_round > 1)
        t["zone_mix"][z] = fam[m].value_counts(normalize=True).to_dict()
        t["cross"][z] = k.cross[m].mean()
        t["land_depth"][z] = k.land_depth[m].mean()
    inc = k.prev1.map(INV)
    for f_in in FAM:
        t["ctx"][f_in] = fam[inc == f_in].value_counts(normalize=True).to_dict()
    for c in ["backhand", "aroundhead"]:
        t[c] = k[c].mean()
    for e in ["error", "winner"]:
        t[e] = (k.ending == e).mean()
    return t


PROFILES = {"style11": lambda s, tour: p_style11(s, tour)}
for name, parts in {"lresid": [_lresid], "lresid+place+out": [_lresid, _placement, _outcomes],
                    "zone": [_zone_mix], "ctx": [_ctx_mix], "place": [_placement],
                    "zone+place+out": [_zone_mix, _placement, _outcomes],
                    "zone+ctx+place+out": [_zone_mix, _ctx_mix, _placement, _outcomes]}.items():
    PROFILES[name] = make(parts)
    for tau in [20, 50]:
        PROFILES[f"{name}|tau{tau}"] = make(parts, tau)


# ---------------------------------------------------------------- evaluation

def _ward(Z, k=4):
    Z = np.nan_to_num(Z)
    return fcluster(linkage(Z, "ward"), k, "maxclust")


def _p_union(s, tour):
    o = {f"s11:{k}": v for k, v in p_style11(s, tour).items()}
    o.update(make([_lresid, _placement, _outcomes], 50)(s, tour))
    return o


PROFILES["style11+lresid+place+out|tau50"] = _p_union
PROFILES["tempo"] = make([_tempo_pos])
PROFILES["place+tempo"] = make([_placement, _tempo_pos], 50)


def _p_union2(s, tour):
    o = _p_union(s, tour)
    o.update(make([_tempo_pos])(s, tour))
    return o


def _p_s11t(s, tour):
    o = p_style11(s, tour)
    o.update(make([_tempo_pos])(s, tour))
    return o


PROFILES["all"] = _p_union2


def _ctrl(s, tour):
    """Control, not a candidate: only what the half's matches are (gender, year, dataset), no play."""
    yr = s.drop_duplicates("match").match.str.extract(r"(20\d\d)")[0].astype(float)
    return {"women": float(s.women.iloc[0]), "year": yr.mean(), "ss22": (s.drop_duplicates("match").source == "ShuttleSet22").mean()}


PROFILES["ctrl_gender_year"] = _ctrl
PROFILES["tempo_rel"] = make([_tempo_rel])


def _p_s11tr(s, tour):
    o = p_style11(s, tour)
    o.update(make([_tempo_rel])(s, tour))
    return o


PROFILES["style11+tempo_rel"] = _p_s11tr
PROFILES["style11+tempo"] = _p_s11t


def learned_ranks(za, zb, metric, k_folds=4, lam=0.5, seed=0):
    """Re-ID ranks under a distance learned ONLY from other players (players split into k folds):
    diag  -> each feature weighted by 1 / within-player variance (A-B differences of training players)
    full  -> Mahalanobis with the shrunk within-player covariance (LDA-style)."""
    n = len(za)
    folds = np.random.default_rng(seed).permutation(n) % k_folds
    rank = np.zeros(n, int)
    for f in range(k_folds):
        tr, q = folds != f, np.where(folds == f)[0]
        dlt = za[tr] - zb[tr]
        Sw = np.cov(dlt, rowvar=False) / 2  # per-half noise
        if metric == "diag":
            M = np.diag(1 / (np.diag(Sw) + lam))
        else:
            M = np.linalg.inv((1 - lam) * Sw + lam * np.diag(np.diag(Sw)).mean() * np.eye(len(Sw)))
        for i in q:
            dd = zb - za[i]
            D = np.einsum("ij,jk,ik->i", dd, M, dd)
            rank[i] = (D < D[i]).sum()
    return rank


DECONF = os.environ.get("G4_DECONF", "1") == "1"  # residualise profiles on gender, year, dataset
UNIT = os.environ.get("G4_UNIT", "match")  # "match" (spec) or "event" (stricter: halves share no tournament)


def evaluate(fn, d, players, reps=R, tour=None, metric=None):
    rows, hits = [], []
    by_p = {p: d[d.hitter == p] for p in players}
    for rep in range(reps):
        rng = np.random.default_rng(1000 + rep)
        A, B, halves_A, halves_B = [], [], [], []
        for p in players:
            s = by_p[p]
            ms = np.array(sorted(s[UNIT].unique()), dtype=object)
            rng.shuffle(ms)
            h = len(ms) // 2
            halves_A.append((p, ms[:h])); halves_B.append((p, ms[h:]))
            A.append(fn(s[s[UNIT].isin(ms[:h])], tour))
            B.append(fn(s[s[UNIT].isin(ms[h:])], tour))
        A, B = pd.DataFrame(A), pd.DataFrame(B)
        if DECONF:
            # identity-free: regress every feature on what the half's matches ARE (gender, mean year,
            # ShuttleSet22 share), fit on all halves pooled, keep residuals. Removes era / annotation-batch
            # / gender signal that re-identifies players without saying anything about how they play.
            C = pd.DataFrame([_ctrl(by_p[p][by_p[p][UNIT].isin(x)], None) for p, x in halves_A] +
                             [_ctrl(by_p[p][by_p[p][UNIT].isin(x)], None) for p, x in halves_B]).to_numpy(float)
            C = np.column_stack([np.ones(len(C)), np.nan_to_num(C - np.nanmean(C, 0))])
            Y = pd.concat([A, B], ignore_index=True)
            Y = Y.fillna(Y.mean()).fillna(0)
            beta, *_ = np.linalg.lstsq(C, Y.to_numpy(float), rcond=None)
            Res = Y.to_numpy(float) - C @ beta
            A = pd.DataFrame(Res[:len(A)], columns=Y.columns)
            B = pd.DataFrame(Res[len(A):], columns=Y.columns)
        keep = A.columns[(A.notna().mean() > .9) & (B.notna().mean() > .9)]
        A, B = A[keep].fillna(A[keep].mean()), B[keep].fillna(B[keep].mean())
        a, b = A.to_numpy(float), B.to_numpy(float)
        mu, sd = a.mean(0), a.std(0) + 1e-9
        ca, cb = _ward((a - mu) / sd), _ward((b - mu) / sd)
        o = score_g4(a, b, players, ca, cb)["overall"]
        za, zb = (a - mu) / sd, (b - mu) / sd
        D = ((za[:, None] - zb[None]) ** 2).sum(-1)
        # ties broken at random (expected hit): a tie with the true match is not a free win
        lt = (D < np.diag(D)[:, None] - 1e-12).sum(1)
        eq = (np.abs(D - np.diag(D)[:, None]) <= 1e-12).sum(1) - 1
        rank = lt + eq / 2.0
        if metric:
            rank = learned_ranks(za, zb, metric, seed=rep)
            o["reid_top5"] = float((rank < 5).mean())
        hits.append(np.clip((5 - lt) / (eq + 1), 0, 1) if not metric else (rank < 5).astype(float))
        o.update(reid_top1=float((rank == 0).mean()), mean_rank=float(rank.mean() + 1), d=int(a.shape[1]))
        rows.append(o)
    out = pd.DataFrame(rows)
    out.attrs["hits"] = np.array(hits)  # (reps, players): query found in top 5
    return out


def paired(cand: pd.DataFrame, inc: pd.DataFrame) -> dict:
    """Players are the units (like folds in G1): per-player top-5 hit rate over repeats, paired."""
    g = cand.attrs["hits"].mean(0) - inc.attrs["hits"].mean(0)
    return {"mean": float(g.mean()), "se": float(g.std(ddof=1) / np.sqrt(len(g))),
            "players_better": int((g > 0).sum()), "players_worse": int((g < 0).sum()), "n": int(len(g))}


def main(names):
    d = prepare()
    cnt = d.groupby("hitter")[UNIT].nunique()
    players = sorted(cnt[cnt >= MIN_MATCHES].index)
    tour = tour_table(d)  # pooled over all 72 tuning matches (a population prior, no player identity)
    print(f"{len(players)} players with >= {MIN_MATCHES} {UNIT}es; R={R}; chance top5={min(5, len(players)) / len(players):.3f}")
    res = {}
    inc = os.environ.get("G4_INCUMBENT")
    if inc and inc not in names:
        names = [inc] + list(names)
    for n in names:
        base, _, metric = n.partition("@")
        r = evaluate(PROFILES[base], d, players, tour=tour, metric=metric or None)
        res[n] = r
        m = r.mean()
        print(f"{n:32s} d={int(m.d):3d}  r={m.split_half_r:.3f}  top5={m.reid_top5:.3f}  top1={m.reid_top1:.3f}  "
              f"rank={m.mean_rank:.2f}  ari={m.ari:.3f}", flush=True)
        ledger.append("run", goal="g4", model=n, split=f"halves_by_{UNIT}" + ("_deconf" if DECONF else ""), seed=0,
                      overall={k: float(v) for k, v in m.items()},
                      per_fold={}, protocol={"unit": UNIT, "min_units": MIN_MATCHES, "repeats": R, "n_players": len(players)})
        if inc and n != inc:
            pr = paired(r, res[inc])
            print(f"   vs {inc}: top5 gain {pr['mean']:+.3f} +- {pr['se']:.3f} (better {pr['players_better']}, worse {pr['players_worse']} of {pr['n']})")
            res[n].attrs["paired"] = pr
            ok = pr["mean"] > 2 * pr["se"] and pr["players_better"] > pr["players_worse"]
            ledger.append("decision", goal="g4", candidate=n, incumbent=inc, metric="reid_top5",
                          protocol=f"halves_by_{UNIT}" + ("_deconf" if DECONF else ""), paired=pr,
                          accepted=False, would_pass_this_protocol=bool(ok),
                          note="per-player paired top-5 gain over repeats; accept needs > 2 SE on match halves AND same sign > 1 SE on event halves")
    return res


if __name__ == "__main__":
    main(sys.argv[1:] or list(PROFILES))
