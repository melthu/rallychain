"""Automatic shuttle-track cleanup (no labels): main-camera filter, jump-and-return removal, short-gap refill.
clean(rb, scene, seg) -> (clean DataFrame Frame,Visibility,X,Y, stats). Steps, in order:
  0 phantom: the exact same pixel in >= PHANTOM_N frames of the match (TrackNet outputs a fixed point when it sees no shuttle) -> removed
  1 off-camera: frames whose thumbnail correlates < OFF_CORR with the match's main-camera view (shuttle_labels.scene)
    -> no shuttle (close-ups, replays, alternate angles, overlays)
  2 excursions: runs of 1..MAX_EXC visible frames that sit > JUMP px from the line joining the points before and after,
    while those two points are < JUMP px apart (tracker snapped to a board/shoe/light and came back) -> removed
  3 isolated: a single point > JUMP px from both neighbours -> removed
  4 refill: gaps of <= MAX_GAP frames inside one rally window and main camera, cubic through +-K points (shuttle_labels.fill)
python reconstruction/clean_track.py <rallies_ball.csv> <scene.npy> <framemap.csv> <out.csv>"""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import shuttle_labels as SL
JUMP, MAX_EXC = 60, 5
PHANTOM_N = 15   # the same exact pixel output in >= this many frames of a match is TrackNet's no-shuttle phantom (checked by eye)
STEPS = ('phantom', 'offcam', 'excursion', 'isolated', 'oneway', 'after', 'refill')
ONLY = None   # set of step names to apply (None = all), for one-step-at-a-time scoring
def on(k): return ONLY is None or k in ONLY

def clean(rb, scene, seg):
    n = len(rb); x = rb.X.values.astype(float); y = rb.Y.values.astype(float); v = rb.Visibility.values > 0
    main = np.r_[scene, np.zeros(max(0, n - len(scene)))][:n] >= SL.OFF_CORR; st = dict(frames=n, main=int(main.sum()), vis_raw=int(v.sum()))
    if on('phantom'):
        key = pd.Series(np.round(x).astype(int) * 10000 + np.round(y).astype(int)); cnt = key[v].value_counts()
        ph = v & (key.map(cnt).fillna(0).values >= PHANTOM_N); st['phantom_removed'] = int(ph.sum()); v = v & ~ph
    st['off_camera_removed'] = int((v & ~main).sum()) if on('offcam') else 0; v = v & main if on('offcam') else v
    exc = np.zeros(n, bool)
    for L in range(1, MAX_EXC + 1):
        for i in np.where(v[1:n - L])[0] + 1:
            if not (v[i - 1] and v[i + L - 1] and v[i + L] and v[i:i + L].all() and seg[i - 1] == seg[i + L]): continue
            if np.hypot(x[i - 1] - x[i + L], y[i - 1] - y[i + L]) >= JUMP: continue
            t = np.arange(1, L + 1) / (L + 1); mx = x[i - 1] + t * (x[i + L] - x[i - 1]); my = y[i - 1] + t * (y[i + L] - y[i - 1])
            if np.hypot(x[i:i + L] - mx, y[i:i + L] - my).min() > JUMP: exc[i:i + L] = True
    exc &= on('excursion'); st['excursion_removed'] = int(exc.sum()); v &= ~exc
    xp, yp = np.r_[np.nan, np.where(v, x, np.nan)[:-1]], np.r_[np.nan, np.where(v, y, np.nan)[:-1]]
    xn, yn = np.r_[np.where(v, x, np.nan)[1:], np.nan], np.r_[np.where(v, y, np.nan)[1:], np.nan]
    iso = v & ~(np.hypot(x - xp, y - yp) <= JUMP) & ~(np.hypot(x - xn, y - yn) <= JUMP) & (np.isfinite(xp) | np.isfinite(xn))
    iso &= on('isolated'); st['isolated_removed'] = int(iso.sum()); v &= ~iso
    # 5 one-way jumps: a jump > JUMP px into a spot where the track then sits still (a sign, a light): drop until it moves on
    # 6 after landing (still for 15 frames, so the slow apex of a high lift does not count): once the rally's last flight has come to rest, nothing more is shuttle flight in this window
    def still(i, L=5, r=12): j = [k for k in range(i, min(n, i + L)) if v[k]]; return len(j) >= L - 1 and np.hypot(x[j] - x[j[0]], y[j] - y[j[0]]).max() < r
    oneway = np.zeros(n, bool); after = np.zeros(n, bool)
    vi = np.where(v)[0]
    for a, b in zip(vi[:-1], vi[1:]):
        if seg[a] == seg[b] and b - a <= 3 and np.hypot(x[b] - x[a], y[b] - y[a]) > JUMP * (b - a) and still(b, 5, 40):
            k = b; run = []
            while k < n and seg[k] == seg[b] and (not v[k] or np.hypot(x[k] - x[b], y[k] - y[b]) < 25): run.append(k); k += 1
            # a fixed spot (sign, light) is left by another jump; a real shuttle (held for the serve, lying, slow apex) moves off smoothly
            j = [q for q in run if v[q]]; nx = [q for q in range(k, min(n, k + 3)) if v[q] and seg[q] == seg[b]]
            smooth = bool(j) and len(nx) >= 2 and np.hypot(x[nx[0]] - x[j[-1]], y[nx[0]] - y[j[-1]]) <= JUMP * (nx[0] - j[-1]) \
                and np.hypot(x[nx[1]] - x[nx[0]], y[nx[1]] - y[nx[0]]) <= JUMP * (nx[1] - nx[0])
            if not smooth: oneway[run] = v[run]
    oneway &= on('oneway'); st['oneway_removed'] = int(oneway.sum()); v &= ~oneway
    for sg in np.unique(seg):
        idx = np.where((seg == sg) & v)[0]
        if len(idx) < 10: continue
        step = np.r_[np.inf, np.hypot(np.diff(x[idx]), np.diff(y[idx]))]; mov = (step >= 2) & (step <= JUMP) & (np.r_[99, np.diff(idx)] <= 2)
        runs = np.flatnonzero(np.convolve(mov.astype(int), np.ones(10, int), 'valid') == 10)   # 10 consecutive flight steps
        if not len(runs): continue
        last = runs[-1] + 9   # index into idx of the end of the last long flight run
        for q in range(last, len(idx) - 5):
            if still(idx[q], 15, 14): after[idx[q] + 6:] |= (seg[idx[q] + 6:] == sg) & v[idx[q] + 6:]; break
    after &= on('after'); st['after_landing_removed'] = int(after.sum()); v &= ~after
    xi, yi, m = SL.fill(np.where(v, x, np.nan), np.where(v, y, np.nan), v, np.where(main, seg, -1 - np.arange(n)))
    m &= ~v & main & on('refill'); st['refilled'] = int(m.sum())
    X = np.where(v, x, np.where(m, xi, 0)); Y = np.where(v, y, np.where(m, yi, 0)); V = (v | m).astype(int)
    st['vis_clean'] = int(V.sum())
    return pd.DataFrame({'Frame': rb.Frame.values, 'Visibility': V, 'X': np.round(X).astype(int), 'Y': np.round(Y).astype(int)}), st

if __name__ == '__main__':
    rb = pd.read_csv(sys.argv[1]); sc = np.load(sys.argv[2]); fm = pd.read_csv(sys.argv[3])
    seg = (fm.set.values * 1000 + fm.rally.values)[:len(rb)]
    out, st = clean(rb, sc, seg); out.to_csv(sys.argv[4], index=False); print(st)
