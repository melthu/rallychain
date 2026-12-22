"""Shuttle pseudo-labels for TrackNet fine-tuning, built from the rally clip of one match. No gold is used.

Per frame of rallies.mp4 the output label is one of
  ok      tracker point kept: inside a smooth track piece of >= MIN_PIECE frames
  interp  gap of <= MAX_GAP frames between two ok pieces, filled by a cubic through +-K ok points on each side,
          kept only if that cubic also fits the ok points within FIT_PX
  eye     placed/confirmed by Claude from a time-coded motion composite (eyelabel.py), merged in later
  none    shuttle judged not in the picture (out of frame, or tracker silent inside a court-view frame with no
          motion candidate) -> TrackNet target is an empty heatmap
  off     not a court view (close-up, replay angle, crowd): excluded from training
  unk     unresolved: excluded from training
Scene filter: thumbnail correlation with the clip's median court-view thumbnail."""
import os, sys, numpy as np, pandas as pd, cv2
sys.path.insert(0, os.path.dirname(__file__))
import framefeat
MIN_PIECE, JUMP_PX, MAX_GAP, K, FIT_PX, OFF_CORR = 5, 40, 8, 6, 4.0, 0.85

def thumbs(clip, w=64, h=36):
    cap = cv2.VideoCapture(clip); T = []
    while True:
        ok = cap.grab()
        if not ok: break
        _, f = cap.retrieve(); T.append(cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (w, h), interpolation=cv2.INTER_AREA))
    return np.array(T, np.float32)

def scene(T):
    X = T.reshape(len(T), -1); X = X - X.mean(1, keepdims=True); X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-6
    ref = np.median(X, 0); ref /= np.linalg.norm(ref); c = X @ ref
    ref = np.median(X[c > np.quantile(c, 0.5)], 0); ref /= np.linalg.norm(ref)   # re-centre on the court-view half
    return X @ ref

def pieces(x, y, v, seg):
    """Split visible frames into pieces with consecutive steps < JUMP_PX (gaps of 1 frame allowed inside a piece)."""
    lab = np.zeros(len(x), int); pid = 0; last = -10
    for i in np.where(v)[0]:
        if i - last > 2 or seg[i] != seg[last] or np.hypot(x[i] - x[last], y[i] - y[last]) > JUMP_PX * (i - last): pid += 1
        lab[i] = pid; last = i
    return lab

def fill(x, y, ok, seg):
    """Cubic fill of short gaps between ok frames in the same segment; returns (xi, yi, mask)."""
    xi, yi, m = x.copy(), y.copy(), np.zeros(len(x), bool)
    idx = np.where(ok)[0]
    for a, b in zip(idx[:-1], idx[1:]):
        if b - a < 2 or b - a - 1 > MAX_GAP or seg[a] != seg[b]: continue
        if b - a <= 3 and np.hypot(x[b] - x[a], y[b] - y[a]) < JUMP_PX * (b - a):   # 1-2 frame gap: linear
            g = np.arange(a + 1, b); w = (g - a) / (b - a)
            xi[g] = x[a] + w * (x[b] - x[a]); yi[g] = y[a] + w * (y[b] - y[a]); m[g] = True; continue
        L = idx[(idx <= a) & (idx > a - 3 * K)][-K:]; R = idx[(idx >= b) & (idx < b + 3 * K)][:K]
        if len(L) < 3 or len(R) < 3: continue
        t = np.r_[L, R].astype(float); t0 = t.mean()
        px, py = np.polyfit(t - t0, x[t.astype(int)], 3), np.polyfit(t - t0, y[t.astype(int)], 3)
        res = np.hypot(np.polyval(px, t - t0) - x[t.astype(int)], np.polyval(py, t - t0) - y[t.astype(int)])
        if res.max() > FIT_PX: continue
        g = np.arange(a + 1, b); xi[g] = np.polyval(px, g - t0); yi[g] = np.polyval(py, g - t0); m[g] = True
    return xi, yi, m

def build(match, T=None):
    W = f'{framefeat.WORK}/{match}'; clip = f'{W}/rallies.mp4'
    b = pd.read_csv(f'{W}/rallies_ball.csv'); fm = pd.read_csv(f'{W}/framemap.csv')
    n = min(len(b), len(fm)); b, fm = b.iloc[:n], fm.iloc[:n]
    x, y, v = b.X.values.astype(float), b.Y.values.astype(float), b.Visibility.values > 0
    seg = (fm.set.values * 1000 + fm.rally.values)
    if T is None:
        tp = f'{W}/thumbs.npy'
        T = np.load(tp) if os.path.exists(tp) else thumbs(clip); np.save(tp, T)
    c = scene(T[:n]); off = c < OFF_CORR
    pid = pieces(x, y, v & ~off, seg); sz = np.bincount(pid)
    ok = (pid > 0) & (sz[pid] >= MIN_PIECE) & ~off
    xi, yi, im = fill(x, y, ok, seg)
    lab = np.where(off, 'off', np.where(ok, 'ok', np.where(im, 'interp', 'unk')))
    return pd.DataFrame(dict(frame=np.arange(n), src_frame=fm.src_frame.values, set=fm.set.values, rally=fm.rally.values,
                             x=np.where(ok | im, xi, np.nan).round(1), y=np.where(ok | im, yi, np.nan).round(1),
                             label=lab, corr=c.round(3), raw_vis=v.astype(int)))

def selftest(match, L, n=400, seed=0):
    """Hide runs of 2..MAX_GAP ok frames inside long ok stretches, re-fill, report pixel error (label quality, no gold)."""
    rng = np.random.default_rng(seed); ok = (L.label == 'ok').values; x, y = L.x.values, L.y.values; seg = (L.set * 1000 + L.rally).values
    errs = []; cand = np.where(np.convolve(ok, np.ones(2 * K + MAX_GAP + 2), 'same') >= 2 * K + MAX_GAP + 2)[0]
    for i in rng.choice(cand, min(n, len(cand)), replace=False):
        g = int(rng.integers(2, MAX_GAP + 1)); h = ok.copy(); h[i:i + g] = False
        xi, yi, m = fill(x, y, h, seg)
        for j in range(i, i + g):
            if m[j]: errs.append(np.hypot(xi[j] - x[j], yi[j] - y[j]))
    e = np.array(errs); return dict(n=len(e), med=float(np.median(e)), p90=float(np.quantile(e, .9)), within4=float((e <= 4).mean()))

if __name__ == '__main__':
    for m in sys.argv[1:]:
        L = build(m); L.to_csv(f'{framefeat.WORK}/{m}/shuttle_labels.csv', index=False)
        print(m, L.label.value_counts().to_dict(), selftest(m, L))
