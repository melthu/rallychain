"""Hit detection v2: candidate events from the shuttle track (sharp turns + image-y extrema), then a
dynamic program that picks a subsequence where hitters ALTERNATE near/far, scoring each pick by event
strength and by how much closer the shuttle is to the assigned player than to the other one."""
import numpy as np, pandas as pd
from scipy.signal import find_peaks
import events

def player_dist(X, Y, players, n):
    D = {}
    for s in ['near', 'far']:
        P = players[players.side == s].set_index('frame'); d = np.full(n, np.nan)
        for t in P.index:
            if t >= n or np.isnan(X[t]): continue
            r = P.loc[t]; h = r.y2 - r.y1
            dx = max(r.x1 - X[t], 0, X[t] - r.x2); dy = max(r.y1 - Y[t], 0, Y[t] - r.y2)
            k = events.kp(r); wr = k[[9, 10]]; wr = wr[wr[:, 2] > 0.3]
            dw = np.hypot(wr[:, 0] - X[t], wr[:, 1] - Y[t]).min() / h if len(wr) else 9
            d[t] = min(np.hypot(dx, dy) / h, dw)
        D[s] = pd.Series(d).interpolate(limit=5, limit_area='inside').values
    return D

def candidates(X, Y, turn_thr=60, prom=10):
    Yf = pd.Series(Y).interpolate(limit_area='inside').values
    sc = events.turn_score(X, Y)
    a, pa = find_peaks(np.nan_to_num(Yf, nan=-1e4), prominence=prom)      # lowest image point (shuttle came down)
    b, pb = find_peaks(-np.nan_to_num(Yf, nan=1e4), prominence=prom)      # apex in image
    c, pc = find_peaks(sc, height=turn_thr, distance=4)
    ev = {}
    for t, s in zip(a, pa['prominences']): ev[t] = max(ev.get(t, 0), min(s / 60, 2))
    for t, s in zip(b, pb['prominences']): ev[t] = max(ev.get(t, 0), min(s / 60, 2) * 0.6)
    for t, s in zip(c, pc['peak_heights']): ev[t] = max(ev.get(t, 0), min(s / 120, 2))
    ts = sorted(ev); out = []
    for t in ts:  # merge events within 4 frames, keep strongest
        if out and t - out[-1][0] <= 4:
            if ev[t] > out[-1][1]: out[-1] = (t, ev[t])
            continue
        out.append((t, ev[t]))
    return out

def detect(X, Y, players, n, w_str=1.0, w_prox=2.0, d_max=1.2, bias=-1.0, min_gap=7):
    D = player_dist(X, Y, players, n); C = candidates(X, Y)
    sides = ['near', 'far']
    def gain(i, s):
        t, st = C[i]; ds, do = D[s][t], D['far' if s == 'near' else 'near'][t]
        if np.isnan(ds) or ds > d_max: return -np.inf
        do = 2.0 if np.isnan(do) else min(do, 2.0)
        return bias + w_str * st + w_prox * (do - ds)
    # DP over candidates: best[i][s] = best total ending with candidate i hit by s
    N = len(C); best = np.full((N, 2), -np.inf); back = np.full((N, 2), -1)
    for i in range(N):
        for si, s in enumerate(sides):
            g = gain(i, s)
            if g == -np.inf: continue
            best[i, si] = g; prev = -1
            for j in range(i):
                if C[i][0] - C[j][0] < min_gap: continue
                v = best[j, 1 - si]
                if v > -np.inf and v + g > best[i, si]: best[i, si] = v + g; prev = j
            back[i, si] = prev
    if N == 0 or np.all(best == -np.inf): return pd.DataFrame(columns=['frame_num', 'side', 'score', 'prox', 'hit_height'])
    i, si = np.unravel_index(np.argmax(best), best.shape); seq = []
    while i >= 0:
        seq.append((i, si)); j = back[i, si]; si = 1 - si; i = j
    rows = []
    P = {s: players[players.side == s].set_index('frame') for s in sides}
    for i, si in reversed(seq):
        t, st = C[i]; s = sides[si]; hh = 2
        if t in P[s].index:
            k = events.kp(P[s].loc[t]); w = k[[9, 10]]; ok = w[:, 2] > 0.3
            if ok.any() and w[ok, 1].min() < min(k[5, 1], k[6, 1]): hh = 1
        rows.append(dict(frame_num=int(t), side=s, score=st, prox=D[s][t], hit_height=hh))
    return pd.DataFrame(rows)
