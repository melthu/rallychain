"""Score reconstruction output x̂ (stroke records) against ShuttleSet gold x with the G6 scorer.
Protocol: strokes inside gold rally windows (reconstruction/windows.py). A predicted stroke is a TP only if it is within
+-3 frames of a gold stroke AND hitter AND type match (missed strokes count as wrong). Must-not-worsen: median landing
error (m) on time-matched strokes. Folds = splits/folds.csv (fold_a / fold_b); test matches are refused.

pred CSV per match (data/pred/<model>/<match>.csv): set, rally, frame (source-video frame), hitter, type, landing_cx, landing_cy
"""
import os, sys, numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from rallychain.data import load_strokes
from rallychain.eval.scorers import score_g6, match_strokes

CM_PER_UNIT = 2.033  # ShuttleSet court units -> cm (court x 25..325 = 6.10 m)
TEST = set(pd.read_csv(f'{ROOT}/splits/test_matches.csv').match)
FOLDS = pd.read_csv(f'{ROOT}/splits/folds.csv')

def gold_table():
    d = load_strokes(); assert not set(d.match) & TEST
    return d

def score(pred: dict, split='A', gold=None):
    """pred: match -> DataFrame. Matches absent from pred are scored with zero predictions (all gold missed)."""
    gold = gold_table() if gold is None else gold
    fold = dict(zip(FOLDS.match, FOLDS[f'fold_{split.lower()}']))
    P, G, land = [], [], {}
    for m, f in fold.items():
        assert m not in TEST
        gm = gold[gold.match == m].copy()
        Hp = f'{ROOT}/data/work/{m}/H.npy'
        if os.path.exists(Hp):  # gold landing pixels -> the same (detected) court frame as the prediction
            H = np.load(Hp); q = H @ np.vstack([gm.landing_x.values, gm.landing_y.values, np.ones(len(gm))])
            gm['landing_cx'], gm['landing_cy'] = q[0] / q[2], q[1] / q[2]
        pm = pred.get(m, pd.DataFrame(columns=['set', 'rally', 'frame', 'hitter', 'type', 'landing_cx', 'landing_cy']))
        for (s, r), g in gm.groupby(['set', 'rally']):
            p = pm[(pm.set == s) & (pm.rally == r)].sort_values('frame')
            G.append({'fold': f, 'strokes': [{'frame': int(x.frame_num), 'hitter': x.hitter, 'type': x.shot} for x in g.itertuples()]})
            P.append({'fold': f, 'strokes': [{'frame': int(x.frame), 'hitter': x.hitter, 'type': x.type} for x in p.itertuples()]})
            if len(p):
                for i, j in match_strokes(list(p.frame), list(g.frame_num), 3):
                    e = np.hypot(p.landing_cx.iloc[i] - g.landing_cx.iloc[j], p.landing_cy.iloc[i] - g.landing_cy.iloc[j]) * CM_PER_UNIT / 100
                    if np.isfinite(e): land.setdefault(f, []).append(e)
    out = score_g6(P, G)
    allv = np.concatenate([v for v in land.values()]) if land else np.array([np.nan])
    out['overall']['landing_median_m'] = float(np.median(allv))
    out['per_fold']['landing_median_m'] = [float(np.median(land[f])) if f in land else float('nan') for f in sorted(set(fold.values()))]
    out['overall']['n_matches_pred'] = int(sum(m in pred for m in fold))
    return out
