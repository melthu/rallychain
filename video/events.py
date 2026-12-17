"""Shuttle track + players -> hit events -> ShuttleSet-style stroke records.
Hit = sharp change in the shuttle's image-space velocity while it is near a player (bbox/wrists).
Output columns mirror ShuttleSet: ball_round, frame_num, player(side), hit_x/y, landing_x/y,
player_location_x/y, opponent_location_x/y (court units), hit_height (1 overhead / 2 below), plus confidence."""
import numpy as np, pandas as pd
from scipy.signal import savgol_filter
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from court import to_court

def clean_track(sh, n, max_gap=6, jump=120):
    s = sh.set_index('frame').reindex(range(n))
    x, y = s.x.values.astype(float), s.y.values.astype(float)
    vis = s.visible.fillna(0).values.astype(bool) & ~np.isnan(x)
    x[~vis] = np.nan; y[~vis] = np.nan
    # drop isolated outliers: far from both neighbours' interpolation
    for _ in range(2):
        xi = pd.Series(x).interpolate(limit=3, limit_direction='both').values
        yi = pd.Series(y).interpolate(limit=3, limit_direction='both').values
        for t in range(1, n - 1):
            if np.isnan(x[t]): continue
            px, py = np.nanmean([xi[t - 1], xi[t + 1]]), np.nanmean([yi[t - 1], yi[t + 1]])
            if np.hypot(x[t] - px, y[t] - py) > jump: x[t] = y[t] = np.nan
    X = pd.Series(x).interpolate(limit=max_gap, limit_area='inside').values
    Y = pd.Series(y).interpolate(limit=max_gap, limit_area='inside').values
    return X, Y

def turn_score(X, Y, k=4):
    n = len(X); sc = np.zeros(n)
    for t in range(k, n - k):
        a = np.array([X[t] - X[t - k], Y[t] - Y[t - k]]); b = np.array([X[t + k] - X[t], Y[t + k] - Y[t]])
        if np.isnan(a).any() or np.isnan(b).any(): continue
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na < 4 or nb < 4: continue
        ang = np.degrees(np.arccos(np.clip(a @ b / na / nb, -1, 1)))
        sc[t] = ang * min(1.5, max(nb / na, na / nb)) ** 0.5   # also reward speed change
    return sc

def kp(row):
    return np.array([[float(v) for v in p.split(',')] for p in row.kp.split(';')])

def detect_hits(X, Y, players, min_sep=9, thr=45, prox=1.6):
    sc = turn_score(X, Y); n = len(X)
    P = {s: players[players.side == s].set_index('frame') for s in ['near', 'far']}
    cands = []
    for t in range(2, n - 2):
        if sc[t] < thr or sc[t] < sc[max(0, t - min_sep // 2):t + min_sep // 2 + 1].max(): continue
        best = None
        for s in ['near', 'far']:
            if t not in P[s].index: continue
            r = P[s].loc[t]; w, h = r.x2 - r.x1, r.y2 - r.y1; cx, cy = (r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2
            # normalised distance from shuttle to the box centre (box half-diagonal units) and to wrists
            dbox = np.hypot((X[t] - cx) / (w / 2 + 1), (Y[t] - cy) / (h / 2 + 1))
            k = kp(r); wr = k[[9, 10]]; wr = wr[wr[:, 2] > 0.3]
            dwr = (np.hypot(wr[:, 0] - X[t], wr[:, 1] - Y[t]).min() / h) if len(wr) else 9
            d = min(dbox, 1 + 2 * dwr)
            if best is None or d < best[1]: best = (s, d, r, k)
        if best is None or best[1] > prox: continue
        s, d, r, k = best
        overhead = 1 if (k[[9, 10], 2] > 0.3).any() and k[[9, 10], 1][k[[9, 10], 2] > 0.3].min() < min(k[5, 1], k[6, 1]) else 2
        cands.append(dict(frame_num=t, side=s, score=sc[t], prox=d, hit_height=overhead))
    c = pd.DataFrame(cands)
    if c.empty: return c
    # same side twice in a row within 20 frames -> keep the stronger turn (one stroke)
    keep = []
    for r in c.itertuples():
        if keep and keep[-1].side == r.side and r.frame_num - keep[-1].frame_num < 20:
            if r.score > keep[-1].score: keep[-1] = r
            continue
        keep.append(r)
    return pd.DataFrame(keep).drop(columns='Index')

def to_strokes(hits, players, H, X, Y, n):
    P = {s: players[players.side == s].set_index('frame') for s in ['near', 'far']}
    def foot(s, t):
        df = P[s]
        if df.empty: return np.nan, np.nan
        i = df.index[np.argmin(np.abs(df.index - t))]
        return df.loc[i, 'court_x'], df.loc[i, 'court_y']
    rows = []
    for i, h in enumerate(hits.itertuples()):
        opp = 'far' if h.side == 'near' else 'near'
        hx, hy = foot(h.side, h.frame_num); ox, oy = foot(opp, h.frame_num)
        if i + 1 < len(hits):
            nxt = hits.iloc[i + 1]; lx, ly = foot(nxt.side, nxt.frame_num)  # intercept point (ShuttleSet convention)
        else:  # last stroke: last tracked shuttle position, assumed on the floor
            v = np.where(~np.isnan(X))[0]; v = v[v > h.frame_num]
            lx, ly = (to_court(H, np.array([X[v[-1]]]), np.array([Y[v[-1]]])) if len(v) else (np.nan, np.nan))
            lx, ly = float(np.ravel(lx)[0]), float(np.ravel(ly)[0])
        rows.append(dict(ball_round=i + 1, frame_num=h.frame_num, player=h.side, hit_height=h.hit_height,
                         hit_x=hx, hit_y=hy, landing_x=lx, landing_y=ly, player_location_x=hx, player_location_y=hy,
                         opponent_location_x=ox, opponent_location_y=oy, turn_score=h.score, prox=h.prox))
    return pd.DataFrame(rows)
