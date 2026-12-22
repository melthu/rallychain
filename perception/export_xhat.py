"""Export out-of-fold x̂ (video stroke records) for next-shot training: one CSV per split, all processed matches.
Columns: match, set, rally, frame (ShuttleSet label clock), hitter, type, side (near/far), p (hit confidence),
landing_cx/cy, hit_cx/cy (hitter's feet at the hit), player_location_cx/cy (= hit), opponent_location_cx/cy, all in
ShuttleSet court units (ShuttleSet's player_location_* convention: feet). Every row comes from models that never saw
that match (fold models of the given split). No gold label is used to make any field."""
import sys, os, glob, numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [f'{ROOT}/perception', ROOT]
import framefeat

def export(model, split, seed=0, out=None, with_gold=False):
    rows = []
    for f in sorted(glob.glob(f'{ROOT}/data/pred/{model}/{split}{seed}/*.csv')):
        m = os.path.basename(f)[:-4]; p = pd.read_csv(f)
        if not len(p): continue
        F = framefeat.load(m); r, o = framefeat.clock(m); idx = pd.Series(np.arange(len(F)), index=F.src_frame.values)
        feet = np.load(f'{ROOT}/data/work/{m}/pose.npz')['feet']
        k = [idx.get(int(round(fr * r + o))) for fr in p.frame]
        hs = (p.side == 'far').astype(int).values
        for j, (kk, h) in enumerate(zip(k, hs)):
            a = feet[kk, h] if kk is not None else [np.nan] * 2; b = feet[kk, 1 - h] if kk is not None else [np.nan] * 2
            rows.append(dict(match=m, **p.iloc[j].to_dict(), hit_cx=a[0], hit_cy=a[1], player_location_cx=a[0],
                             player_location_cy=a[1], opponent_location_cx=b[0], opponent_location_cy=b[1]))
    D = pd.DataFrame(rows)
    if with_gold:   # for figures only: the matched gold stroke (+-3 frames, as evaluate.py), landing in the same court frame
        from rallychain.data import load_strokes
        from rallychain.eval.scorers import match_strokes
        gold = load_strokes(); D['gold_landing_cx'] = np.nan; D['gold_landing_cy'] = np.nan; D['gold_type'] = None; D['gold_hitter'] = None
        for m in D.match.unique():
            gm = gold[gold.match == m].copy(); H = np.load(f'{ROOT}/data/work/{m}/H.npy')
            q = H @ np.vstack([gm.landing_x.values, gm.landing_y.values, np.ones(len(gm))]); gm['lcx'], gm['lcy'] = q[0] / q[2], q[1] / q[2]
            for (s_, r_), g in gm.groupby(['set', 'rally']):
                sel = D.index[(D.match == m) & (D.set == s_) & (D.rally == r_)]
                if not len(sel): continue
                sel = D.loc[sel].sort_values('frame').index
                for i, j in match_strokes(list(D.loc[sel, 'frame']), list(g.frame_num), 3):
                    D.loc[sel[i], ['gold_landing_cx', 'gold_landing_cy', 'gold_type', 'gold_hitter']] = [g.lcx.iat[j], g.lcy.iat[j], g.shot.iat[j], g.hitter.iat[j]]
    out = out or f'{ROOT}/results/xhat/xhat_{model.replace("@", "_")}_{split}{seed}.csv'
    os.makedirs(os.path.dirname(out), exist_ok=True); D.to_csv(out, index=False, float_format='%.2f'); return out, len(D), D.match.nunique()

if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if not x.startswith('--')]; g = '--gold' in sys.argv
    for sp in (a[1:] or ['A', 'B']): print(export(a[0] if a else 'v0@52', sp, with_gold=g))
