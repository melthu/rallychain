"""Per-frame features for the learned hit/hitter detector, built from cached reconstruction outputs only (no gold).
load(match) -> DataFrame, one row per frame of the rally-window clip, with src_frame/set/rally (window ids), and
gold_targets(match, F) adds y (0 none, 1 near hit, 2 far hit) for training."""
import os, numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = f'{ROOT}/data/work'
IMG_W, IMG_H = 1280.0, 720.0
LAGS = [-8, -6, -4, -3, -2, -1, 1, 2, 3, 4, 6, 8]

def _interp(v, ok, max_gap=8):
    s = pd.Series(np.where(ok, v, np.nan)); return s.interpolate(limit=max_gap, limit_area='inside').values

POSE_SCENE = False   # set by strokes.CFG['pose_scene']
CLOCKFIX = False     # set by strokes.CFG['clockfix']
ROOT_ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CUT_SEG = 10 ** 6   # seg id given to the frames after a cut (load(..., cut=)): kept so positions stay aligned, never decoded

def load(match, rows=None, cut=None):
    """rows=(a, b): only framemap positions a..b-1 (one rally window; positions in the result restart at 0).
    cut=src_frame: frames of the clip after it are blanked (no shuttle, no pose) and moved to seg CUT_SEG, as if the video
    ended there (cutcheck.py). Defaults: the whole match, nothing cut."""
    W = f'{WORK}/{match}'
    fm = pd.read_csv(f'{W}/framemap.csv'); b = pd.read_csv(f'{W}/rallies_ball.csv').set_index('Frame').reindex(range(len(fm)))
    P = np.load(f'{W}/pose.npz'); kp, feet, box = P['kp'], P['feet'], P['box']
    n = min(len(fm), len(kp)); fm = fm.iloc[:n].copy()
    sc = np.load(f'{W}/scene.npy') if POSE_SCENE and os.path.exists(f'{W}/scene.npy') else None
    if rows is not None:
        a, z = rows; fm = fm.iloc[a:z].copy(); b = b.iloc[a:z].copy(); kp, feet, box = kp[a:z], feet[a:z], box[a:z]; n = len(fm)
        if sc is not None: sc = np.r_[sc, np.zeros(max(0, z - len(sc)))][a:z]
    post = np.zeros(n, bool) if cut is None else (fm.src_frame.values > cut)
    if sc is not None:   # pose off the main camera (close-ups, low camera) is not court pose
        off = np.r_[sc, np.zeros(max(0, n - len(sc)))][:n] < 0.85
        kp, feet, box = kp.astype(np.float32).copy(), feet.astype(np.float32).copy(), box.astype(np.float32).copy()
        kp[:n][off] = np.nan; feet[:n][off] = np.nan; box[:n][off] = np.nan
    if post.any():
        kp, feet, box = kp.astype(np.float32).copy(), feet.astype(np.float32).copy(), box.astype(np.float32).copy()
        kp[:n][post] = np.nan; feet[:n][post] = np.nan; box[:n][post] = np.nan; b = b.copy(); b.loc[b.index[post], ['Visibility', 'X', 'Y']] = 0
    vis = (b.Visibility.fillna(0).values[:n] > 0)
    F = pd.DataFrame({'src_frame': fm.src_frame.values, 'set': fm.set.values, 'rally': fm.rally.values})
    # segment id: contiguous runs of the same window (rally)
    F['seg'] = (F[['set', 'rally']].diff().abs().sum(1) > 0).cumsum()
    if post.any(): F.loc[post, 'seg'] = CUT_SEG
    F['vis'] = vis.astype(np.float32)
    for c, s in [('X', IMG_W), ('Y', IMG_H)]:
        F[f's{c.lower()}'] = np.concatenate([_interp(g.values, g.values > 0) for _, g in pd.Series(np.where(vis, b[c].values[:n], 0)).groupby(F.seg.values)]) / s
    g = F.groupby('seg')
    for c in ['sx', 'sy']:
        F[f'v{c}'] = g[c].diff(); F[f'a{c}'] = g[f'v{c}'].diff()
        F[f'v{c}_f'] = -g[c].diff(-1)
    F['speed'] = np.hypot(F.vsx, F.vsy); F['turn'] = np.hypot(F.vsx_f - F.vsx, F.vsy_f - F.vsy)
    F['vy_flip'] = np.sign(F.vsy) * np.sign(F.vsy_f)
    for s, nm in [(0, 'n'), (1, 'f')]:
        k = kp[:n, s]; bx = box[:n, s]; hgt = (bx[:, 3] - bx[:, 1]) / IMG_H
        F[f'{nm}_h'] = hgt; F[f'{nm}_cx'] = (bx[:, 0] + bx[:, 2]) / 2 / IMG_W; F[f'{nm}_cy'] = (bx[:, 1] + bx[:, 3]) / 2 / IMG_H
        F[f'{nm}_feetx'] = feet[:n, s, 0]; F[f'{nm}_feety'] = feet[:n, s, 1]
        for wi, wn in [(9, 'lw'), (10, 'rw')]:
            wx, wy = k[:, wi, 0] / IMG_W, k[:, wi, 1] / IMG_H
            F[f'{nm}_{wn}d'] = np.hypot(wx - F.sx, wy - F.sy) / np.maximum(hgt, 1e-3)
            F[f'{nm}_{wn}up'] = (k[:, 5, 1] - k[:, wi, 1]) / IMG_H / np.maximum(hgt, 1e-3)  # wrist above shoulder
        F[f'{nm}_wd'] = F[[f'{nm}_lwd', f'{nm}_rwd']].min(1)
        F[f'{nm}_bd'] = np.hypot(F.sx - F[f'{nm}_cx'], F.sy - F[f'{nm}_cy']) / np.maximum(hgt, 1e-3)
        F[f'{nm}_relx'] = (F.sx - F[f'{nm}_cx']) / np.maximum(hgt, 1e-3); F[f'{nm}_rely'] = (F.sy - F[f'{nm}_cy']) / np.maximum(hgt, 1e-3)
        F[f'{nm}_vwd'] = g[f'{nm}_wd'].diff() if False else F.groupby('seg')[f'{nm}_wd'].diff()
        for j, jn in [(0, 'nose'), (5, 'ls'), (6, 'rs'), (7, 'le'), (8, 're'), (9, 'lw'), (10, 'rw'), (11, 'lh'), (12, 'rh')]:   # body-relative joints (swing)
            F[f'{nm}_j{jn}x'] = (k[:, j, 0] / IMG_W - F[f'{nm}_cx']) / np.maximum(hgt, 1e-3); F[f'{nm}_j{jn}y'] = (k[:, j, 1] / IMG_H - F[f'{nm}_cy']) / np.maximum(hgt, 1e-3)
    base = ['vis', 'sx', 'sy', 'vsx', 'vsy', 'asx', 'asy', 'speed', 'turn', 'n_wd', 'f_wd', 'n_bd', 'f_bd', 'n_rely', 'f_rely', 'n_relx', 'f_relx']
    g = F.groupby('seg')
    lagged = {f'{c}@{L}': g[c].shift(-L) for c in base for L in LAGS}
    F = pd.concat([F, pd.DataFrame(lagged)], axis=1)
    F['t_in_seg'] = g.cumcount(); F['t_to_end'] = g.cumcount(ascending=False)
    return F

def feature_cols(F):
    return [c for c in F.columns if c not in ('src_frame', 'set', 'rally', 'seg', 'y', 'match') and not (c[:3] in ('n_j', 'f_j'))]   # joints feed only the swing type features

def gold_targets(F, gold_m, clk, halfw=1):
    """gold_m: gold strokes of this match (frame_num at label fps). clk = (ratio, offset) from clock()."""
    y = np.zeros(len(F), np.int8); idx = pd.Series(np.arange(len(F)), index=F.src_frame.values)
    for r in gold_m.itertuples():
        f = int(round(r.frame_num * clk[0])) + clk[1]; side = 2 if r.player_location_cy < 480 else 1
        for d in range(-halfw, halfw + 1):
            if f + d in idx.index: y[idx[f + d]] = side
    F = F.copy(); F['y'] = y; return F

def clock(match, gold_m=None, F=None):
    """(ratio, offset): source-video frame = label frame * ratio + offset. offset = coarse (offset.txt) + fine (fine.txt,
    computed once from the shuttle track's turn signal vs gold stroke times, a clock reference only)."""
    W = f'{WORK}/{match}'; a, b = open(f'{W}/fps.txt').read().split(); ratio = float(a) / float(b)
    off = int(open(f'{W}/offset.txt').read()) if os.path.exists(f'{W}/offset.txt') else 0
    fp = f'{W}/fine.txt'
    if not os.path.exists(fp):
        if gold_m is None or F is None: return ratio, off
        import align
        d, s = align.fine(F.turn.values, list(F.src_frame.values), list((gold_m.frame_num * ratio).round().astype(int) + off))
        open(fp, 'w').write(f'{d} {s:.3f}')
    fix = 0
    if CLOCKFIX and os.path.exists(f'{ROOT_}/splits/clockfix.csv'):   # label-clock corrections found from predicted hits vs gold times
        cf = pd.read_csv(f'{ROOT_}/splits/clockfix.csv'); fix = int(cf.delta[cf.match == match].sum())
    return ratio, off + int(open(fp).read().split()[0]) + fix
