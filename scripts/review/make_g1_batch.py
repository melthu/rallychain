"""Build a G1 review batch: N rally moments with the model's top-3 next shots (type + landing).

Usage: python scripts/review/make_g1_batch.py results/review/fold0.npz --n 40 --out review/batches/g1-<date>.json
Moments are drawn from the fold the predictions are out-of-fold for (dev matches only; the 14
locked test matches never load). Canary matches (splits/canary_matches.csv) are skipped by default (--exclude).
Coordinates are in court units (x 25..325, y 150..810, net y 480, ~2 cm per unit), turned so the
player about to hit is on the bottom half. Rotation, not mirror: forehand side stays put.
"""
import argparse, datetime, json, os, sys
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rallychain.data import SHOT_TYPES  # noqa: E402
from rallychain.tasks import dev_strokes  # noqa: E402
from videos import video_urls, match_titles  # noqa: E402

NET, MID = 480.0, 175.0


def rot(x, y, flip):
    return (2 * MID - x, 2 * NET - y) if flip else (x, y)


def pt(x, y, flip):
    if pd.isna(x) or pd.isna(y):
        return None
    a, b = rot(float(x), float(y), flip)
    return [round(a, 1), round(b, 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pred"); ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--per-match", type=int, default=3); ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--exclude", default=os.path.join(ROOT, "splits/canary_matches.csv")); ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="D blend: C memory transformer + LightGBM at contact (PR #5), weight 0.5")
    a = ap.parse_args()
    z = np.load(a.pred); d = dev_strokes(); vids = video_urls(d); titles = match_titles(d)
    excl = set(pd.read_csv(a.exclude).match) if a.exclude and os.path.exists(a.exclude) else set()
    pos = {int(i): k for k, i in enumerate(z["idx"])}
    cand = d.loc[z["idx"]]
    cand = cand[(cand.ball_round >= 3) & cand.match.isin(vids) & ~cand.match.isin(excl)
                & cand.player_location_cy.notna() & cand.hit_cy.notna()]
    rng = np.random.default_rng(a.seed)
    order = rng.permutation(cand.index.values); picked, per = [], {}
    used_rallies = set()
    for i in order:
        r = d.loc[i]
        if per.get(r.match, 0) >= a.per_match or r.rally_id in used_rallies:
            continue
        picked.append(i); per[r.match] = per.get(r.match, 0) + 1; used_rallies.add(r.rally_id)
        if len(picked) == a.n:
            break
    items = []
    for k, i in enumerate(sorted(picked, key=lambda i: (d.loc[i, "match"], i))):
        t = d.loc[i]; j = pos[int(i)]
        rally = d[(d.rally_id == t.rally_id) & (d.index <= i)]
        flip = bool(t.player_location_cy < NET)  # next hitter on the far half -> turn the court
        strokes = []
        for _, s in rally.iloc[:-1].iterrows():
            strokes.append(dict(n=int(s.ball_round), type=s.shot, by=s.hitter,
                                me=bool(s.hitter == t.hitter),
                                hit=pt(s.hit_cx, s.hit_cy, flip) or pt(s.player_location_cx, s.player_location_cy, flip),
                                land=pt(s.landing_cx, s.landing_cy, flip)))
        P = z["P"][j]; top = np.argsort(-P)[:3]
        preds = []
        for c in top:
            w = np.exp(z["land_logw"][j, c]); mu = z["land_mu"][j, c]; sg = z["land_sig"][j, c]
            comps = [dict(w=round(float(w[q]), 3),
                          mu=[round(float(mu[q, 0] * 150 + MID), 1), round(float(mu[q, 1] * 330 + NET), 1)],
                          sd=[round(float(sg[q, 0] * 150), 1), round(float(sg[q, 1] * 330), 1)])
                     for q in range(len(w)) if w[q] >= 0.05]
            preds.append(dict(type=SHOT_TYPES[c], p=round(float(P[c]), 3), land=comps))
        url, fps = vids[t.match]
        t0 = float(rally.frame_num.iloc[0]) / fps if pd.notna(rally.frame_num.iloc[0]) else None
        th = float(t.frame_num) / fps if pd.notna(t.frame_num) else None
        truth_rank = int(np.where(np.argsort(-P) == t.y)[0][0]) + 1
        items.append(dict(
            id=f"m{k + 1:02d}", match=t.match, title=titles.get(t.match, t.match),
            hitter=t.hitter, opponent=t.opponent, set=int(t.set), rally=int(t.rally),
            score=[int(t.score_hitter), int(t.score_opponent)], stroke=int(t.ball_round),
            strokes=strokes,
            now=dict(me=pt(t.player_location_cx, t.player_location_cy, flip),
                     opp=pt(t.opponent_location_cx, t.opponent_location_cy, flip),
                     contact=pt(t.hit_cx, t.hit_cy, flip),
                     height="above net" if t.hit_height == 1 else "below net" if t.hit_height == 2 else None),
            preds=preds,
            truth=dict(type=t.shot, rank=truth_rank, p=round(float(P[t.y]), 3),
                       land=pt(t.landing_cx, t.landing_cy, flip)),
            video=dict(url=url, rally_start=None if t0 is None else round(max(0, t0 - 3), 1),
                       hit=None if th is None else round(th, 1), approx=False)))
    batch = dict(
        id=os.path.splitext(os.path.basename(a.out))[0], check="G1", kind="topk",
        title=f"G1 next shot: {len(items)} rally moments",
        question="Are these three shots what a pro would consider here?",
        help="Judge the set of three, type and where it lands. Yes if a top player would realistically pick any of them and none is silly.",
        answers=[dict(v="yes", label="Plausible", key="y"), dict(v="no", label="Not plausible", key="n")],
        pass_rule=dict(answer="yes", at_least=0.9),
        created=datetime.date.today().isoformat(), model=a.model,
        source=f"out-of-fold predictions for CV fold {int(z['fold'])} (dev matches only; model never saw these matches)",
        items=items)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(batch, fh, ensure_ascii=False, separators=(",", ":"))
    top3 = np.mean([it["truth"]["rank"] <= 3 for it in items])
    print(f"{len(items)} items from {len(per)} matches; actual shot in top-3 for {top3:.0%}")


if __name__ == "__main__":
    main()
