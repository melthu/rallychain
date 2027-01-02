"""Perception model v0: per-frame LightGBM hit/hitter detector -> peak decoding -> stroke rows -> shot-type LightGBM
-> hitter names (torso-appearance identity) -> landing (receiver's feet at the next hit; last stroke: last shuttle point).
Cross-validated by match: predictions for a match come only from models fit on other folds' matches.
python reconstruction/strokes.py --split A --seed 0 [--name v0]"""
import os, sys, json, argparse, numpy as np, pandas as pd, lightgbm as lgb
from scipy.signal import find_peaks
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, f'{ROOT}/reconstruction', f'{ROOT}/video']
import framefeat, camera
from rallychain.data import load_strokes, DATA_ROOT, norm_name
WORK = framefeat.WORK
TEST = set(pd.read_csv(f'{ROOT}/splits/test_matches.csv').match)
FOLDS = pd.read_csv(f'{ROOT}/splits/folds.csv')
CFG = dict(sameside=0, sameside_flip=0.0, pl_stage=False, f3net=False, type_w={}, camfit=False, cut_next=False, flight2d=False, hit_main=False, type_jitter=(), type_n_est=400, type_leaves=31, swing=False, f3d=False, land3d=True, ends_rule=False, ends_auto=False, pose_scene=False, clockfix=False, no_rally_len=False, hit_main_thr=0.85, no_seg_time=False, no_seg_end=False, hit_ignore_bad=False, neg_keep=0.15, thr=0.35, min_gap=6, smooth=1, n_est=300, lr=0.05, leaves=63)

def ready():
    return sorted(m for m in FOLDS.match if os.path.exists(f'{WORK}/{m}/features.done') and m not in TEST)

def clk(m):
    return framefeat.clock(m)

F3CTX = None   # (context, cache) for flight3d.feats on one rally window (cutcheck.py)
_cache = {}
def frames(m, gold):
    if m not in _cache:
        framefeat.POSE_SCENE = CFG.get('pose_scene', False); framefeat.CLOCKFIX = CFG.get('clockfix', False); camera.FIT = CFG.get('camfit', False); F = framefeat.load(m); g = gold[gold.match == m]; c = framefeat.clock(m, g, F)
        F = framefeat.gold_targets(F, g, c)
        if CFG.get('hit_ignore_bad'):   # ShuttleSet placeholders (strokes sharing one frame in a rally, or 'unknown' with no player location): neither hit nor non-hit in hit training
            bad = g[g.duplicated(['set', 'rally', 'frame_num'], keep=False) | ((g.type == '未知球種') & g.player_location_cy.isna())]
            F['y'] = F.y.astype(np.int8); y = F.y.values.copy(); idx = pd.Series(np.arange(len(F)), index=F.src_frame.values)
            for r in bad.itertuples():
                f = int(round(r.frame_num * c[0])) + c[1]
                for d in range(-3, 4):
                    if f + d in idx.index: y[idx[f + d]] = -1
            F['y'] = y
        F['match'] = m; _cache[m] = F
    return _cache[m]

def fit_hit(ms, gold, seed):
    rng = np.random.default_rng(seed); parts = []
    for m in ms:
        F = frames(m, gold); keep = (F.y > 0) | ((F.y == 0) & (rng.random(len(F)) < CFG['neg_keep'])); parts.append(F[keep])
    T = pd.concat(parts); cols = [c for c in framefeat.feature_cols(T) if not (CFG.get('no_seg_time') and c in ('t_in_seg', 't_to_end')) and not (CFG.get('no_seg_end') and c == 't_to_end')]   # position in the clip: learns where ShuttleSet clips start/end
    clf = lgb.LGBMClassifier(n_estimators=CFG['n_est'], learning_rate=CFG['lr'], num_leaves=CFG['leaves'], subsample=0.8, subsample_freq=1,
                             colsample_bytree=0.7, random_state=seed, verbose=-1)
    clf.fit(T[cols], T.y); return clf, cols

def decode(F, P):
    """P: (n,3) probs. Peaks of P(hit) per rally window; side = argmax near/far around the peak."""
    out = []
    ph = P[:, 1] + P[:, 2]
    for seg, idx in F.groupby('seg').indices.items():
        p = ph[idx]
        if CFG['smooth']: p = np.convolve(p, np.ones(3) / 3, 'same')
        pk, _ = find_peaks(p, height=CFG['thr'], distance=CFG['min_gap'])
        for k in pk:
            i = idx[k]; lo, hi = max(k - 1, 0), min(k + 2, len(idx))
            side = 'near' if P[idx[lo:hi], 1].sum() >= P[idx[lo:hi], 2].sum() else 'far'
            out.append(dict(i=i, seg=seg, src_frame=int(F.src_frame.iat[i]), set=int(F.set.iat[i]), rally=int(F.rally.iat[i]), side=side, p=float(p[k])))
    return pd.DataFrame(out)

def stroke_feats(F, S):
    """Geometry/appearance features per stroke from rally reconstruction only."""
    S = S.sort_values(['seg', 'i']).reset_index(drop=True)
    S['k'] = S.groupby('seg').cumcount(); S['n_in_rally'] = S.groupby('seg').i.transform('size')
    S['is_last'] = (S.k == S.n_in_rally - 1).astype(int)
    nxt = S.groupby('seg').i.shift(-1); prv = S.groupby('seg').i.shift(1)
    S['dt_next'] = (nxt - S.i).fillna(-1); S['dt_prev'] = (S.i - prv).fillna(-1)
    S['near'] = (S.side == 'near').astype(int)
    def at(col, ii): ii = np.clip(np.nan_to_num(ii, nan=0).astype(int), 0, len(F) - 1); return F[col].values[ii]
    for nm in ['n', 'f']:
        for c in ['feetx', 'feety', 'h', 'lwup', 'rwup', 'relx', 'rely']:
            S[f'{nm}_{c}'] = at(f'{nm}_{c}', S.i)
    S['hit_feetx'] = np.where(S.near == 1, S.n_feetx, S.f_feetx); S['hit_feety'] = np.where(S.near == 1, S.n_feety, S.f_feety)
    S['rcv_feetx'] = np.where(S.near == 1, S.f_feetx, S.n_feetx); S['rcv_feety'] = np.where(S.near == 1, S.f_feety, S.n_feety)
    S['hit_wup'] = np.where(S.near == 1, np.fmax(S.n_lwup, S.n_rwup), np.fmax(S.f_lwup, S.f_rwup))
    S['hit_rely'] = np.where(S.near == 1, S.n_rely, S.f_rely); S['hit_relx'] = np.where(S.near == 1, S.n_relx, S.f_relx)
    for L in [0, 2, 4, 6, 8, 12]:
        for c in ['sx', 'sy', 'vis']: S[f'{c}+{L}'] = at(c, S.i + L)
        S[f'dsy+{L}'] = S[f'sy+{L}'] - S['sy+0']; S[f'dsx+{L}'] = S[f'sx+{L}'] - S['sx+0']
    S['speed+2'] = at('speed', S.i + 2)
    # landing estimate: receiver's feet at the next hit; last stroke: last tracked shuttle point of the window
    nx = S.groupby('seg').i.shift(-1)
    land_x = np.where(S.near == 1, at('f_feetx', nx), at('n_feetx', nx)); land_y = np.where(S.near == 1, at('f_feety', nx), at('n_feety', nx))
    S['next_rcv_feetx'], S['next_rcv_feety'] = land_x, land_y
    for c in ['dt_next', 'hit_feetx', 'hit_feety', 'rcv_feetx', 'rcv_feety', 'hit_wup', 'next_rcv_feetx', 'next_rcv_feety', 'speed+2']:
        S[f'prev_{c}'] = S.groupby('seg')[c].shift(1)
    if CFG.get('swing'):   # the hitter's body-relative arm/shoulder/hip joints from 8 frames before to 4 after the hit, and wrist speed
        J = ['nose', 'ls', 'rs', 'le', 're', 'lw', 'rw', 'lh', 'rh']; W = {}
        for L in (-8, -6, -4, -2, 0, 2, 4):
            for jn in J:
                for ax in 'xy':
                    W[f'sw_{jn}{ax}{L:+d}'] = np.where(S.near == 1, at(f'n_j{jn}{ax}', S.i + L), at(f'f_j{jn}{ax}', S.i + L))
        for w in ('lw', 'rw'):
            sp = [np.hypot(W[f'sw_{w}x{a:+d}'] - W[f'sw_{w}x{b:+d}'], W[f'sw_{w}y{a:+d}'] - W[f'sw_{w}y{b:+d}']) for a, b in ((-8, -6), (-6, -4), (-4, -2), (-2, 0), (0, 2), (2, 4))]
            with np.errstate(all='ignore'): W[f'sw_{w}_vmax'] = np.nanmax(np.vstack(sp), 0)
            W[f'sw_{w}_vhit'] = sp[3]
        S = pd.concat([S, pd.DataFrame(W, index=S.index)], axis=1)
    cut = lambda L, v: np.where((S.dt_next.values > 0) & (L > S.dt_next.values), np.nan, v)   # nothing after the next hit (next shot predicts it)
    if CFG.get('cut_next') or CFG.get('flight2d'):
        for L in (2, 4, 6, 8, 12):
            for c in ('sx', 'sy', 'vis', 'dsy', 'dsx'): S[f'{c}+{L}'] = cut(L, S[f'{c}+{L}'].values)
        S['speed+2'] = cut(2, S['speed+2'].values)
        for c in [c for c in S.columns if c.startswith('sw_') and c[-2:] in ('+2', '+4')]: S[c] = cut(int(c[-1]), S[c].values)
    if CFG.get('flight2d'):   # whole flight to the next hit in the image (by eye: push vs lift, net vs lift are told apart by the apex 15-30 frames on), and the receiver's run
        W = {}
        for L in (16, 20, 25, 30):
            for c in ('sy', 'vis'): W[f'fl_{c}+{L}'] = np.where(S.dt_next.values < 0, at(c, S.i + L), np.where(L <= S.dt_next.values, at(c, S.i + L), np.nan))
            W[f'fl_dsy+{L}'] = W[f'fl_sy+{L}'] - S['sy+0'].values
        sy, vis = F.sy.values, F.vis.values; mn = np.full(len(S), np.nan); tmn = mn.copy(); fv = mn.copy(); spanx = mn.copy()
        for k, (i0, dn) in enumerate(zip(S.i.values, S.dt_next.values)):
            i1 = min(len(F), i0 + (int(dn) if dn > 0 else 40)); v = vis[i0:i1] > 0
            if v.sum() >= 2:
                yy = sy[i0:i1][v]; mn[k] = yy.min() - sy[i0]; tmn[k] = np.argmin(np.where(v, sy[i0:i1], 9)) / max(1, i1 - i0); fv[k] = v.mean()
                xx = F.sx.values[i0:i1][v]; spanx[k] = xx[-1] - xx[0]
        W['fl_minsy'] = mn; W['fl_tmin'] = tmn; W['fl_visfrac'] = fv; W['fl_dx'] = spanx
        for L in (10, 20):
            W[f'fl_rcvdy+{L}'] = np.where(S.near == 1, at('f_feety', S.i + L), at('n_feety', S.i + L)) - S.rcv_feety.values
            W[f'fl_rcvdx+{L}'] = np.where(S.near == 1, at('f_feetx', S.i + L), at('n_feetx', S.i + L)) - S.rcv_feetx.values
            W[f'fl_rcvdy+{L}'] = cut(L, W[f'fl_rcvdy+{L}']); W[f'fl_rcvdx+{L}'] = cut(L, W[f'fl_rcvdx+{L}'])
        W['fl_rcvdx_next'] = S.next_rcv_feetx.values - S.rcv_feetx.values; W['fl_rcvdy_next'] = S.next_rcv_feety.values - S.rcv_feety.values
        S = pd.concat([S, pd.DataFrame(W, index=S.index)], axis=1)
    if CFG.get('f3d') or CFG.get('land3d'):   # 3D flight features (physics fit hit -> next hit), plus the previous flight's
        import flight3d
        X = flight3d.feats(F.match.iat[0], F, S, *(F3CTX or ()))
        for c in X.columns: S[c] = X[c].values
        for c in ['f3_speed', 'f3_elev', 'f3_land_dnet', 'f3_z0', 'f3_apex']: S[f'prev_{c}'] = S.groupby('seg')[c].shift(1)
        if CFG.get('f3net'): S = pd.concat([S, net_feats(S)], axis=1)
    return S

def net_feats(S):
    """Height of the fitted arc where it crosses the net, its margin over the net, the rise from contact to peak, and the
    minimum launch elevation that would clear the net from this contact point (the fitted launch re-simulated in the
    depth/height plane with the same drag model)."""
    import physics
    n = len(S); z0 = S.f3_z0.values; d0 = -S.f3_hit_dnet.values; vd = S.f3_vdepth.values; vl = S.f3_vlat.values
    sp = S.f3_speed.values; el = np.radians(S.f3_elev.values); vz = sp * np.sin(el)
    k = physics.G / physics.VT ** 2; dt = 1 / 120; d, z, a, b, c = d0.copy(), z0.copy(), vd.copy(), vz.copy(), vl.copy()
    netz = np.full(n, np.nan); done = ~np.isfinite(d0 + z0 + vd + vz) | (d0 >= 0)
    for _ in range(360):
        v = np.sqrt(a * a + b * b + c * c); dn = d + a * dt; zn = z + b * dt
        cross = ~done & (d < 0) & (dn >= 0)
        netz[cross] = (z + (zn - z) * (-d / np.maximum(dn - d, 1e-9)))[cross]; done |= cross | (zn < 0)
        a, b, c = a - k * v * a * dt, b - (physics.G + k * v * b) * dt, c - k * v * c * dt; d, z = dn, zn
        if done.all(): break
    need = np.degrees(np.arctan2(1.55 - z0, np.maximum(-d0, 0.3)))
    if CFG.get('f3net') == 'height': return pd.DataFrame({'f3_netz': netz}, index=S.index)   # flight height only (mel: not the contact point)
    return pd.DataFrame({'f3_netz': netz, 'f3_netmargin': netz - 1.55, 'f3_rise': S.f3_apex.values - z0, 'f3_elev_need': need,
                         'f3_elev_excess': S.f3_elev.values - need}, index=S.index)

PL_CONTACT = ('f3_z0', 'prev_f3_z0', 'f3_rise', 'f3_elev_need', 'f3_elev_excess', 'hit_wup', 'hit_rely', 'hit_relx', 'n_h', 'f_h', 'n_lwup', 'n_rwup',
              'f_lwup', 'f_rwup', 'sx+0', 'sy+0', 'dsx+0', 'dsy+0', 'vis+0')
def pl_cols(tc):
    """Push v lift second stage: every type feature except those that describe the contact (its height, the hitter's arm and
    pose at the hit, the shuttle pixel at the hit). mel: push v lift is about how high the shot goes, not where it is taken."""
    return [c for c in tc if c not in PL_CONTACT and not c.startswith('sw_')]

TYPE_COLS = None
def type_cols(S):
    return [c for c in S.columns if (CFG.get('f3d') or 'f3_' not in c) and c not in ('i', 'seg', 'src_frame', 'set', 'rally', 'side', 'match', 'type', 'hitter', 'gold_j', 'p',
                                               'landing_cx', 'landing_cy', 'frame') and not (CFG.get('no_rally_len') and c in ('n_in_rally', 'is_last'))]

def match_gold(S, g, ratio, tol=3):
    from rallychain.eval.scorers import match_strokes
    S = S.copy(); S['type'] = None; S['gframe'] = np.nan
    for (s, r), gg in g.groupby(['set', 'rally']):
        sel = S.index[(S.set == s) & (S.rally == r)]
        if not len(sel): continue
        pf = list((S.loc[sel, 'src_frame'] / ratio).round()); gf = list(gg.frame_num)
        for a, b in match_strokes(pf, gf, tol): S.loc[sel[a], 'type'] = gg.shot.iat[b]
    return S

def landing_xy(F, S, H):
    """Landing in court units (detected-H frame)."""
    import court2
    lx, ly = S.next_rcv_feetx.values.copy(), S.next_rcv_feety.values.copy()
    for k in np.where(S.is_last.values == 1)[0]:
        idx = F.index[F.seg == S.seg.iat[k]]; idx = idx[idx > S.i.iat[k]]
        v = idx[F.vis.values[idx] > 0]
        if len(v):
            x, y = court2.to_court(H, np.array([F.sx.iat[v[-1]] * framefeat.IMG_W]), np.array([F.sy.iat[v[-1]] * framefeat.IMG_H])); lx[k], ly[k] = x[0], y[0]
    return lx, ly

def identities(m, F, S):
    """Map side -> player name per rally: 2-means on torso appearance across the match, then one bit of match metadata
    (which player started on the near side, set 1) names the clusters."""
    P = np.load(f'{WORK}/{m}/pose.npz')
    if 'torso' not in P.files: return None
    T = P['torso'][:len(F)]; segs = sorted(F.seg.unique()); D = {}
    for sg in segs:
        idx = np.where(F.seg.values == sg)[0]
        d = [np.nanmedian(T[idx, s], 0) for s in (0, 1)]
        if all(np.isfinite(x).all() for x in d): D[sg] = d
    if len(D) < 4: return None
    X = np.array([v for d in D.values() for v in d])
    from sklearn.cluster import KMeans
    km = KMeans(2, n_init=10, random_state=0).fit(X); c = km.cluster_centers_
    orient = {}
    for sg, (dn, df) in D.items():
        a = np.linalg.norm(dn - c[0]) + np.linalg.norm(df - c[1]); b = np.linalg.norm(dn - c[1]) + np.linalg.norm(df - c[0])
        orient[sg] = 0 if a <= b else 1   # 0: near is cluster 0
    return orient

def ends_rule(F, orient):
    """Change of ends: players swap ends every set and once in set 3 (when the leader reaches 11). Returns seg -> 0/1 flip
    relative to set 1. The set-3 switch rally is placed where appearance (orient) agrees best, if appearance agrees with the
    rule on sets 1-2; otherwise at the 16th rally (a typical first-to-11 point)."""
    R = F.groupby('seg').agg(set=('set', 'first'), rally=('rally', 'first')).sort_values(['set', 'rally'])
    flip = {sg: (0 if st == 1 else 1) for sg, st in zip(R.index, R.set)}
    s3 = R[R.set == 3].index.tolist(); trust = False
    if orient:
        both = [sg for sg in R.index if sg in orient and R.set[sg] in (1, 2)]
        if both:
            agree = np.mean([orient[sg] == flip[sg] for sg in both]); agree = max(agree, 1 - agree); trust = agree > 0.9
            g = 0 if np.mean([orient[sg] == flip[sg] for sg in both]) >= 0.5 else 1   # appearance label of "set-1 orientation"
    if s3:
        cands = range(min(10, len(s3)), len(s3) + 1)
        if trust:
            sc = lambda k: sum((orient[sg] ^ g) == (0 if i < k else 1) for i, sg in enumerate(s3) if sg in orient)  # noqa: E731
            k = max(cands, key=sc)
        else: k = min(15, len(s3))
        for i, sg in enumerate(s3): flip[sg] = 0 if i < k else 1
    return flip

def appearance_ok(F, orient, min_agree=0.9):
    """True if torso-appearance identities follow the change of ends between sets 1 and 2 (players swap ends every set).
    When they don't (e.g. the clusters split near-lit from far-lit players, so the near player is "the same" all match),
    names from appearance swap whole sets; ends_auto then falls back to the change-of-ends rule."""
    if not orient: return False
    R = F.groupby('seg').set.first(); sets = {sg: R[sg] for sg in orient if sg in R.index and R[sg] in (1, 2)}
    if not any(v == 1 for v in sets.values()) or not any(v == 2 for v in sets.values()): return True   # nothing to check
    agree = np.mean([orient[sg] == (0 if st == 1 else 1) for sg, st in sets.items()])
    return max(agree, 1 - agree) >= min_agree

_meta = None
def start_near(m):
    """Name of the player on the near side in set 1, from match metadata (downcourt) -- documented, one bit per match."""
    global _meta
    if _meta is None:
        rows = []
        for src in ['ShuttleSet/set', 'CoachAI-Challenge-IJCAI2023/ShuttleSet22/set']:
            t = pd.read_csv(f'{DATA_ROOT}/{src}/match.csv'); t['match'] = t.video.map(norm_name); rows.append(t[['match', 'winner', 'loser', 'downcourt']])
        _meta = pd.concat(rows).drop_duplicates('match').set_index('match')
    r = _meta.loc[m]; return (r.winner, r.loser) if r.downcourt == 0 else (r.loser, r.winner)

def fit_fold(tr, gold, seed):
    """Hit model, type model (and the optional push/lift model) fit on the training matches tr."""
    plclf = plc = None
    clf, cols = fit_hit(tr, gold, seed)
    # type model: trained on gold-timed strokes of training matches with reconstruction features
    TS = []
    for m in tr:
        F = frames(m, gold); g = gold[gold.match == m]; r, o = clk(m)
        idx = pd.Series(np.arange(len(F)), index=F.src_frame.values)
        gi = [(idx.get(int(round(x.frame_num * r)) + o), x) for x in g.itertuples()]
        S = pd.DataFrame([dict(i=i, seg=F.seg.iat[i], src_frame=int(F.src_frame.iat[i]), set=x.set, rally=x.rally,
                               side='far' if x.player_location_cy < 480 else 'near', type=x.shot) for i, x in gi if i is not None])
        TS.append(stroke_feats(F, S))
        for d in CFG.get('type_jitter', ()):   # the same strokes moved d frames, like predicted hits that are off by d (same rally only)
            J = S.copy(); J['i'] = np.clip(J.i + d, 0, len(F) - 1); J = J[F.seg.values[J.i] == J.seg.values]
            J['src_frame'] = F.src_frame.values[J.i]; TS.append(stroke_feats(F, J))
    TS = pd.concat(TS); TS = TS[TS.type != 'unknown']; tc = type_cols(TS)  # 'unknown' is never a valid prediction
    tclf = lgb.LGBMClassifier(n_estimators=CFG['type_n_est'], learning_rate=0.05, num_leaves=CFG['type_leaves'], subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.7, random_state=seed, verbose=-1).fit(TS[tc], TS.type, sample_weight=TS.type.map(lambda t: CFG.get('type_w', {}).get(t, 1.0)).values)
    if CFG.get('pl_stage'):
        plc = pl_cols(tc); PL = TS[TS.type.isin(['push', 'lift'])]
        plclf = lgb.LGBMClassifier(n_estimators=CFG['type_n_est'], learning_rate=0.05, num_leaves=CFG['type_leaves'], subsample=0.8, subsample_freq=1,
                                   colsample_bytree=0.7, random_state=seed, verbose=-1).fit(PL[plc], PL.type)
    return clf, cols, tclf, tc, plclf, plc

def predict_match(m, F, models, tr, gold, scene=None, names=None):
    """Strokes of match m from its frame table F with one fold's models (fit_fold on tr): S with every stroke feature,
    type, hitter, landing and label-clock frame, and the seg -> near-player-name map. For one rally window (cutcheck.py):
    scene = its scene scores, names = the near-player names from the whole-match run, and F3CTX set."""
    clf, cols, tclf, tc, plclf, plc = models
    P = clf.predict_proba(F[cols])
    sc = f'{WORK}/{m}/scene.npy'
    if CFG.get('hit_main') and (scene is not None or os.path.exists(sc)):   # no hits on close-ups/replays (seen by eye: serve hits fired on the opening close-up)
        z = scene if scene is not None else np.load(sc); z = np.r_[z, np.ones(max(0, len(F) - len(z)))][:len(F)] < CFG['hit_main_thr']; P = P.copy(); P[z, 1:] = 0
    P = P.copy(); P[F.seg.values == framefeat.CUT_SEG, 1:] = 0   # after a cut: no video
    S = decode(F, P)
    if CFG.get('sameside') and len(S):   # singles: one side cannot hit twice in a row; of two same-side hits closer than sameside label frames keep the likelier
        N = CFG['sameside']
        if N == 'auto':   # 0.5th percentile of the gap between two same-side gold strokes (k, k+2) in this fold's training matches
            gt = gold[gold.match.isin(tr)].sort_values(['match', 'set', 'rally', 'frame_num'])
            N = float((gt.groupby(['match', 'set', 'rally']).frame_num.shift(-2) - gt.frame_num).dropna().quantile(0.005))
        gv = N * clk(m)[0]
        while True:
            S = S.sort_values('src_frame').reset_index(drop=True); key = S.set.astype(str) + '_' + S.rally.astype(str)
            pair = (key.values[1:] == key.values[:-1]) & (S.side.values[1:] == S.side.values[:-1]) & (np.diff(S.src_frame.values) <= gv)
            if not pair.any(): break
            j = int(np.flatnonzero(pair)[0]); lo = j if S.p.iat[j] < S.p.iat[j + 1] else j + 1
            if CFG.get('sameside_flip') and min(S.p.iat[j], S.p.iat[j + 1]) >= CFG['sameside_flip']:
                S.loc[lo, 'side'] = {'near': 'far', 'far': 'near'}[S.side.iat[lo]]   # both look like real hits: the side call is the likelier mistake
            else: S = S.drop(index=lo)
    if not len(S): return S, {}
    S = stroke_feats(F, S); S['type'] = tclf.predict(S[tc])
    if CFG.get('pl_stage'):   # strokes the type model calls push or lift get re-decided by the contact-blind push v lift model
        q = S.type.isin(['push', 'lift']).values
        if q.any(): S.loc[q, 'type'] = plclf.predict(S.loc[q, plc])
    H = np.load(f'{WORK}/{m}/H.npy'); S['landing_cx'], S['landing_cy'] = landing_xy(F, S, H)
    if CFG.get('land3d'):   # landing = 3D shuttle position at the receiver's hit (fit end), or floor point for the last stroke
        import camera
        sg = np.where(S.side == 'near', -1, 1); last = S.is_last.values == 1
        lx = np.where(last, S.f3_land_x, S.f3_end_x); ly = 6.7 + sg * np.where(last, S.f3_land_dnet, S.f3_end_dnet)
        ok = np.isfinite(lx) & np.isfinite(ly); S['landing_cx'] = S.landing_cx.astype(float); S['landing_cy'] = S.landing_cy.astype(float)
        S.loc[ok, 'landing_cx'] = lx[ok] * camera.U + 25; S.loc[ok, 'landing_cy'] = ly[ok] * camera.U + 150
    orient = identities(m, F, S) if names is None else None; a, b = start_near(m)
    if names is not None: near_name = names
    elif CFG.get('ends_rule') or (CFG.get('ends_auto') and not appearance_ok(F, orient)):
        near_name = {sg: (a if fl == 0 else b) for sg, fl in ends_rule(F, orient).items()}
    elif orient:
        o1 = pd.Series(orient); ref = o1[F.loc[F.seg.isin(o1.index)].groupby('seg').set.first() == 1].mode()
        ref = int(ref.iat[0]) if len(ref) else 0
        near_name = {sg: (a if o == ref else b) for sg, o in orient.items()}
    else:
        near_name = {}
    S['hitter'] = [ (near_name.get(sg, a) if sd == 'near' else ({a: b, b: a}[near_name.get(sg, a)]))
                    for sg, sd in zip(S.seg, S.side)]
    r, o = clk(m); S['frame'] = ((S.src_frame - o) / r).round().astype(int)   # label-clock frame numbers
    return S, near_name

def run(split='A', seed=0, name='v0', matches=None):
    gold = load_strokes(); assert not set(gold.match) & TEST
    ms = matches or ready(); fold = dict(zip(FOLDS.match, FOLDS[f'fold_{split.lower()}']))
    out_dir = f'{ROOT}/data/pred/{name}/{split}{seed}'; os.makedirs(out_dir, exist_ok=True)
    import court2  # noqa
    for f in sorted(set(fold[m] for m in ms)):
        tr = [m for m in ms if fold[m] != f]; te = [m for m in ms if fold[m] == f]
        if not tr: continue
        clf, cols, tclf, tc, plclf, plc = fit_fold(tr, gold, seed)
        for m in te:
            S, _ = predict_match(m, frames(m, gold), (clf, cols, tclf, tc, plclf, plc), tr, gold)
            if not len(S): pd.DataFrame().to_csv(f'{out_dir}/{m}.csv'); continue
            S[['set', 'rally', 'frame', 'hitter', 'type', 'side', 'p', 'landing_cx', 'landing_cy']].to_csv(f'{out_dir}/{m}.csv', index=False)
    return out_dir

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--split', default='A'); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--name', default='v0')
    a = ap.parse_args(); print(run(a.split, a.seed, a.name))
