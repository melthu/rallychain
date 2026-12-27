"""Per-stroke 3D flight features: batched physics fit (same model as physics.py: quadratic drag, RK4 at the video rate)
of every flight hit_k -> hit_{k+1} of a match at once, by robust Levenberg-Marquardt with a finite-difference Jacobian.
Priors: flight starts at the hit point (shuttle pixel back-projected onto the vertical plane through the hitter's feet) and,
when there is a next hit, ends at the receiver's hit point. Used as type/landing features; nothing here sees gold.
feats(match, F, S) -> DataFrame aligned with S (needs columns i, seg, side; sorted by seg, i)."""
import os, pickle, numpy as np, pandas as pd
import camera, physics, framefeat, contact3d
# (near, far) share of box height to move the ankle pixel down (see rally3d.ANKLE_PX). Set it with env RC_ANKLE_PX='0.03,0.11' so worker
# processes inherit it; it is part of the cache name, so fits with and without it never mix.
ANKLE_PX = tuple(float(x) for x in os.environ['RC_ANKLE_PX'].split(',')) if os.environ.get('RC_ANKLE_PX') else None
G, VT = physics.G, physics.VT
NMAX = 90
CAUSAL_START = os.environ.get('RC_F3CAUSAL', '0') == '1'   # hit-frame shuttle pixel: when not seen at the hit, take the last raw sighting up to 8 frames before (never later frames)
# contact fix (on unless RC_F3FIX=0), same as the adopted 3D rally: contact plane through the hitter's front ankle, contact at least
# 0.2 m up and 0.3 m on the hitter's side of the net, and a soft penalty when a flight the opponent hit back crosses below the net
FIX = os.environ.get('RC_F3FIX', '1') == '1'; ZMIN, SIDE, NET_W = (0.2, 0.3, 100.0) if FIX else (0.05, 0.0, 0.0)
# last-shot model (on unless RC_F3LAST=0), same as rally3d.LAST_V2: the rally's last flight is fitted with physics.fit_last (stops in
# the net or rests on the floor) on the track up to the first 10-frame gap, at most 2.5 s, and its landing is where that model comes to rest
LAST = FIX and os.environ.get('RC_F3LAST', '1') == '1'
# contact reach prior (off unless RC_CONTACT_W>0, bodies from RC_BODIES): soft penalty on a hit point farther than physics.REACH_HI from the
# hitter's nearer 3D wrist, body at the hit frame only (else up to 2 frames before; never later frames). Part of the cache name.
CONTACT_W = float(os.environ.get('RC_CONTACT_W', '0'))
EXTRA = ['f3_x0', 'f3_y0', 'f3_med_px_toland', 'f3_ends_net']   # stored in the cache for the export, not model features
def cache_path(m, work): return f'{work}/{m}/flight3d_cache' + ('_camfit' if camera.FIT else '') + ('_fix' if FIX else '') + ('_last' if LAST else '') + ('_causal' if CAUSAL_START else '') + ('_ank%g_%g' % ANKLE_PX if ANKLE_PX else '') + ('_cw%g' % CONTACT_W if CONTACT_W else '') + '.pkl'
COLS = ['f3_z0', 'f3_speed', 'f3_elev', 'f3_vdepth', 'f3_vlat', 'f3_apex', 'f3_endz', 'f3_end_dnet', 'f3_end_x', 'f3_land_dnet',
        'f3_land_x', 'f3_land_t', 'f3_dur', 'f3_rms', 'f3_nvis', 'f3_hit_dnet']

def _sim(x, n, dt):
    """x: (B,6) -> P: (B,n,3), V at last step (B,3)."""
    p, v = x[:, :3].copy(), x[:, 3:].copy(); P = np.zeros((len(x), n, 3)); k = G / VT ** 2; g = np.array([0, 0, -G])
    def acc(v): return g - k * np.linalg.norm(v, axis=1, keepdims=True) * v
    for t in range(n):
        P[:, t] = p
        k1v = acc(v); k1p = v; k2v = acc(v + .5 * dt * k1v); k2p = v + .5 * dt * k1v
        k3v = acc(v + .5 * dt * k2v); k3p = v + .5 * dt * k2v; k4v = acc(v + dt * k3v); k4p = v + dt * k3v
        p = p + dt / 6 * (k1p + 2 * k2p + 2 * k3p + k4p); v = v + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
    return P, v, p

def _proj(cam, P):
    sh = P.shape; X = P.reshape(-1, 3) @ cam['R'].T + cam['t']; X = X @ cam['K'].T
    return (X[:, :2] / X[:, 2:3]).reshape(sh[:-1] + (2,))

def fit_flights(cam, flights, dt, iters=30, w_prior=30.0, w_end=10.0, fs=8.0):
    """flights: list of dict(uv (n,2), vis (n,), ph (3,), pe (3,) or None). Returns list of dict(x, P, rms)."""
    B = len(flights)
    if not B: return []
    n = min(max(len(f['uv']) for f in flights), NMAX)
    L = np.array([min(len(f['uv']), n) for f in flights])
    UV = np.zeros((B, n, 2)); VIS = np.zeros((B, n), bool); PH = np.array([f['ph'] for f in flights], float)
    PE = np.array([f['pe'] if f['pe'] is not None else f['ph'] for f in flights], float); HE = np.array([f['pe'] is not None for f in flights])
    WRB = np.array([f['wr'] if f.get('wr') is not None else np.zeros((2, 3)) for f in flights], float); HW = np.array([f.get('wr') is not None for f in flights])
    for b, f in enumerate(flights):
        UV[b, :L[b]] = f['uv'][:L[b]]; VIS[b, :L[b]] = f['vis'][:L[b]]
    UV = np.nan_to_num(UV)
    T = (L - 1) * dt
    vi = np.where(HE[:, None], (PE - PH) / np.maximum(T, dt)[:, None], 0) + np.c_[np.zeros((B, 2)), .5 * G * T]
    lo = np.c_[PH[:, :2] - 1, np.full(B, ZMIN), np.full((B, 3), -110)]; hi = np.c_[PH[:, :2] + 1, np.full(B, 3.8), np.full((B, 3), 110)]
    ANS = np.array([bool(f.get('ans')) for f in flights])
    if SIDE:
        nr = PH[:, 1] > 6.7; lo[nr, 1] = np.maximum(lo[nr, 1], 6.7 + SIDE); hi[~nr, 1] = np.minimum(hi[~nr, 1], 6.7 - SIDE)
        bad = lo[:, 1] >= hi[:, 1]; lo[bad, 1], hi[bad, 1] = np.minimum(lo[bad, 1], hi[bad, 1]) - .5, np.maximum(lo[bad, 1], hi[bad, 1]) + .5
    x = np.clip(np.c_[PH, np.clip(vi, -100, 100)], lo + 1e-6, hi - 1e-6)
    ar = np.arange(B)
    def resid(X, rep=1):
        uv, vis, ph, pe, he, ll, an, wrb, hw = (np.repeat(a, rep, 0) for a in (UV, VIS, PH, PE, HE, L, ANS, WRB, HW))
        P, _, _ = _sim(X, n, dt); q = _proj(cam, P)
        rp = (q - uv) * vis[..., None]
        rh = w_prior * (X[:, :3] - ph)
        re = w_end * (P[np.arange(len(X)), ll - 1] - pe) * he[:, None]
        out = [rp.reshape(len(X), -1), rh, re]
        if CONTACT_W:   # reach prior, robust-weighted like the pixels (column 2n+6, see weights)
            dw = np.linalg.norm(X[:, None, :3] - wrb, axis=2).min(1); out.append((CONTACT_W * np.maximum(0, dw - physics.REACH_HI) * hw)[:, None])
        if NET_W:   # opponent answered: the flight cleared the net
            y = P[..., 1].copy(); t_ = np.arange(n)[None]; y = np.where(t_ < ll[:, None], y, y[np.arange(len(X)), ll - 1][:, None])
            sg = np.sign(y - 6.7); ch = sg[:, 1:] != sg[:, :-1]; has = ch.any(1); k = ch.argmax(1); i_ = np.arange(len(X))
            a, b = P[i_, k], P[i_, k + 1]; den = np.where(np.abs(b[:, 1] - a[:, 1]) > 1e-9, b[:, 1] - a[:, 1], 1.0); t = (6.7 - a[:, 1]) / den
            q = a + t[:, None] * (b - a); nh = 1.524 + 0.026 * np.minimum(1, np.abs(q[:, 0] - 3.05) / 3.05)
            out.append((NET_W * np.maximum(0, nh - q[:, 2]) * has * an)[:, None])
        return np.concatenate(out, 1)
    lam = np.full(B, 1e-2); eps = np.r_[np.full(3, 1e-3), np.full(3, 1e-2)]
    def cost(r, w): return (w * r ** 2).sum(1)
    def weights(r):
        w = np.ones_like(r); k = 2 * n
        w[:, :k] = 1 / np.sqrt(1 + (r[:, :k] / fs) ** 2)
        if CONTACT_W: w[:, k + 6] = 1 / np.sqrt(1 + (r[:, k + 6] / fs) ** 2)
        return w
    r = resid(x); w = weights(r); c = cost(r, w)
    for _ in range(iters):
        Xp = np.repeat(x[:, None], 6, 1) + np.eye(6)[None] * eps[None, None]       # (B,6,6)
        Rp = resid(Xp.reshape(-1, 6), 6).reshape(B, 6, -1)
        J = ((Rp - r[:, None]) / eps[None, :, None]).transpose(0, 2, 1)             # (B,M,6)
        JW = J * w[..., None]; A = JW.transpose(0, 2, 1) @ J; g = (JW * r[..., None]).sum(1)
        A = A + lam[:, None, None] * (np.eye(6)[None] * (np.diagonal(A, axis1=1, axis2=2)[:, :, None] + 1e-6))
        d = -np.linalg.solve(A, g[..., None])[..., 0]
        xn = np.clip(x + d, lo + 1e-6, hi - 1e-6); rn = resid(xn); cn = cost(rn, w)
        acc = cn < c
        x[acc] = xn[acc]; r[acc] = rn[acc]; c[acc] = cn[acc]
        lam = np.where(acc, lam / 3, lam * 4); w = weights(r)
    P, _, _ = _sim(x, n, dt); q = _proj(cam, P); e = np.linalg.norm(q - UV, axis=2)
    out = []
    for b in range(B):
        eb = e[b, :L[b]][VIS[b, :L[b]]]
        out.append(dict(x=x[b], P=P[b, :L[b]], rms=float(np.sqrt(np.mean(eb ** 2))) if len(eb) else np.nan, nvis=int(len(eb))))
    return out

def _land(x, dt):
    """Continue the fitted flight until it reaches the floor: (x, y, t)."""
    P, _, _ = _sim(x[None], 240, dt); z = P[0, :, 2]; k = np.where(z <= 0)[0]
    k = k[0] if len(k) else len(z) - 1; return P[0, k, 0], P[0, k, 1], k * dt

_ctx = {}
def _context(m):
    if m not in _ctx:
        W = f'{framefeat.WORK}/{m}'; H = np.load(f'{W}/H.npy'); cam = camera.calibrate(H)
        Pz = np.load(f'{W}/pose.npz'); feet = Pz['feet']; kp = Pz['kp']; box = Pz['box'] if 'box' in Pz else None
        fps = float(open(f'{W}/fps.txt').read().split()[0])
        raw = pd.read_csv(f'{W}/rallies_ball.csv')
        _ctx[m] = dict(H=H, kp=kp, box=box, cam=cam, feet=feet, dt=1 / fps, fps=fps, rx=raw.X.values.astype(float), ry=raw.Y.values.astype(float),
                       rv=raw.Visibility.values > 0)
    return _ctx[m]

def _feet_m(C, seg_idx, i, side):
    sl = 0 if side == 'near' else 1; feet = C['feet']; x, y = feet[i, sl] if i < len(feet) else (np.nan, np.nan)
    if not np.isfinite(x):
        j = seg_idx[np.isfinite(feet[seg_idx, sl, 0])] if len(seg_idx) else []
        if not len(j): return np.array([3.05, 3.0 if side == 'far' else 10.4])
        k = j[np.argmin(np.abs(j - i))]; x, y = feet[k, sl]
    return np.array([(x - 25) / camera.U, (y - 150) / camera.U])

def _front_m(C, i, side, fm_):
    if not FIX: return fm_
    a = C['kp'][i, 0 if side == 'near' else 1, 15:17]
    if (a[:, 2] < 0.3).any(): return fm_
    if ANKLE_PX is not None and C.get('box') is not None:   # same image-space ankle shift as rally3d.ANKLE_PX
        sl_ = 0 if side == 'near' else 1; bh = C['box'][i, sl_, 3] - C['box'][i, sl_, 1]
        if np.isfinite(bh): a = a.copy(); a[:, 1] += ANKLE_PX[sl_] * bh
    q = (C['H'] @ np.c_[a[:, :2], np.ones(2)].T).T; g = np.c_[(q[:, 0] / q[:, 2] - 25) / camera.U, (q[:, 1] / q[:, 2] - 150) / camera.U]
    j = np.argmin(np.abs(g[:, 1] - 6.7)); ok = np.linalg.norm(g[j] - fm_) < 1.5 and (g[j, 1] - 6.7) * (fm_[1] - 6.7) > 0 and abs(g[j, 1] - 6.7) > 0.3
    return g[j] if ok else fm_

def context_cut(m, a, z, cut=None):
    """_context(m) for framemap positions a..z-1 only, positions restarting at 0; with cut=src_frame the shuttle and pose
    after it are blanked, as framefeat.load(m, rows=(a, z), cut=cut) does (cutcheck.py)."""
    C = dict(_context(m)); post = None
    if cut is not None:
        fm = pd.read_csv(f'{framefeat.WORK}/{m}/framemap.csv').iloc[a:z]; post = fm.src_frame.values > cut
    for k in ('kp', 'box', 'feet', 'rx', 'ry', 'rv'):
        if C.get(k) is None: continue
        v = np.asarray(C[k])[a:z].copy()
        if post is not None and post.any():
            pp = post[:len(v)]
            if k == 'rv': v[pp] = False
            elif k in ('rx', 'ry'): v[pp] = 0
            else: v = v.astype(np.float32); v[pp] = np.nan
        C[k] = v
    return C

def feats(m, F, S, C=None, cache=None):
    """C, cache: a context from context_cut and an in-memory cache dict (not read from or written to disk)."""
    mem = cache is not None
    C = C if C is not None else _context(m); cam, dt = C['cam'], C['dt']
    cp = cache_path(m, framefeat.WORK)
    if not mem: cache = pickle.load(open(cp, 'rb')) if os.path.exists(cp) else {}
    sx, sy = F.sx.values * framefeat.IMG_W, F.sy.values * framefeat.IMG_H
    segs = F.seg.values; seg_index = {sg: idx for sg, idx in F.groupby('seg').indices.items()}
    S = S.reset_index(drop=True); keys, todo, seen = [], [], set()
    for k in range(len(S)):
        i0 = int(S.i.iat[k]); sg = S.seg.iat[k]; side = S.side.iat[k]
        nxt = k + 1 < len(S) and S.seg.iat[k + 1] == sg
        i1 = int(S.i.iat[k + 1]) if nxt else None; side1 = S.side.iat[k + 1] if nxt else None
        key = (i0, i1, side, side1); keys.append(key)
        pkey = keys[-2] if k > 0 and S.seg.iat[k - 1] == sg else None
        if key in cache or key in seen: continue
        seen.add(key)
        sidx = seg_index[sg]
        end = i1 if i1 is not None else min(sidx[-1], i0 + int(2.5 / dt))
        if end - i0 < 3: cache[key] = None; continue
        uv = np.c_[C['rx'][i0:end + 1], C['ry'][i0:end + 1]]; v = C['rv'][i0:end + 1].copy()
        jump = np.r_[False, np.linalg.norm(np.diff(uv, axis=0), axis=1) > 90] & v & np.r_[False, v[:-1]]; v &= ~jump
        if LAST and i1 is None:   # track up to the first gap longer than 10 frames
            vi_ = np.where(v)[0]; d_ = np.diff(vi_); big = np.where(d_ > 10)[0]
            if len(big): cut = vi_[big[0]] + 1; uv, v = uv[:cut], v[:cut]
        if v.sum() < 3: cache[key] = None; continue
        fh = _front_m(C, i0, side, _feet_m(C, sidx, i0, side))
        u0 = (sx[i0], sy[i0])
        if CAUSAL_START:
            b = [j for j in range(i0, max(sidx[0], i0 - 8) - 1, -1) if C['rv'][j]]
            u0 = (C['rx'][b[0]], C['ry'][b[0]]) if b else (np.nan, np.nan)
        ph = physics.plane_point(cam, u0, fh) if np.isfinite(u0[0]) else np.r_[fh, 1.5]; ph[2] = np.clip(ph[2], .05, 3.5)
        pe = None
        if i1 is not None:
            fr = _front_m(C, i1, side1, _feet_m(C, sidx, i1, side1))
            pe = physics.plane_point(cam, (sx[i1], sy[i1]), fr) if np.isfinite(sx[i1]) else np.r_[fr, 1.5]; pe[2] = np.clip(pe[2], .05, 3.5)
        wr = None
        if CONTACT_W:
            WR = contact3d.wrists(m, cam, C['feet']); sl = 0 if side == 'near' else 1
            wr = next((WR[(j, sl)] for j in (i0, i0 - 1, i0 - 2) if (j, sl) in WR), None)
        todo.append((key, dict(uv=uv, vis=v, ph=ph, pe=pe, ans=i1 is not None and side1 != side, pkey=pkey, wr=wr)))
    lasts = [t for t in todo if t[0][1] is None] if LAST else []; todo = [t for t in todo if t[0][1] is not None or not LAST]
    # batch by length to limit padding
    todo.sort(key=lambda t: len(t[1]['uv']))
    for a in range(0, len(todo), 256):
        chunk = todo[a:a + 256]; res = fit_flights(cam, [t[1] for t in chunk], dt)
        for (key, fl), r in zip(chunk, res):
            x = r['x']; P = r['P']; near = key[2] == 'near'; sgn = -1 if near else 1   # +depth = toward the opponent
            lx, ly, lt = _land(x, dt)
            cache[key] = dict(f3_z0=x[2], f3_speed=float(np.linalg.norm(x[3:])), f3_elev=float(np.degrees(np.arctan2(x[5], np.hypot(x[3], x[4])))),
                              f3_vdepth=sgn * x[4], f3_vlat=x[3], f3_apex=float(P[:, 2].max()), f3_endz=float(P[-1, 2]),
                              f3_end_dnet=float(sgn * (P[-1, 1] - 6.7)), f3_end_x=float(P[-1, 0]), f3_land_dnet=float(sgn * (ly - 6.7)),
                              f3_land_x=float(lx), f3_land_t=float(lt), f3_dur=len(P) * dt, f3_rms=r['rms'], f3_nvis=r['nvis'],
                              f3_hit_dnet=float(-sgn * (x[1] - 6.7)), f3_x0=float(x[0]), f3_y0=float(x[1]),
                              f3_med_px_toland=float(np.median(np.linalg.norm(_proj(cam, P[None])[0] - fl['uv'][:len(P)], axis=1)[fl['vis'][:len(P)]])) if fl['vis'][:len(P)].any() else np.nan,
                              f3_ends_net=0.0)
    if LAST:   # rally-ending flights: one at a time with the net/floor model
        for key, fl in lasts:
            ph = fl['ph']
            ft = physics.fit_last(cam, fl['uv'], fl['vis'], dt, ph); x = np.r_[ft['p0'], ft['v0']]
            Pe, Se = physics.simulate_end(ft['p0'], ft['v0'], len(fl['uv']) + int(2.5 / dt), dt); r_ = np.where(Se == 2)[0]
            k_ = int(r_[0]) if len(r_) else len(Pe) - 1; P = ft['P']; near = key[2] == 'near'; sgn = -1 if near else 1
            q = camera.project(cam, Pe[:len(fl['uv'])]); e = np.linalg.norm(q - fl['uv'], axis=1); m_ = fl['vis'] & (np.arange(len(e)) <= k_)
            cache[key] = dict(f3_z0=x[2], f3_speed=float(np.linalg.norm(x[3:])), f3_elev=float(np.degrees(np.arctan2(x[5], np.hypot(x[3], x[4])))),
                              f3_vdepth=sgn * x[4], f3_vlat=x[3], f3_apex=float(Pe[:k_ + 1, 2].max()), f3_endz=float(P[-1, 2]),
                              f3_end_dnet=float(sgn * (P[-1, 1] - 6.7)), f3_end_x=float(P[-1, 0]), f3_land_dnet=float(sgn * (Pe[k_, 1] - 6.7)),
                              f3_land_x=float(Pe[k_, 0]), f3_land_t=k_ * dt, f3_dur=len(P) * dt, f3_rms=ft['rms_px'], f3_nvis=int(fl['vis'].sum()),
                              f3_hit_dnet=float(-sgn * (x[1] - 6.7)), f3_x0=float(x[0]), f3_y0=float(x[1]),
                              f3_med_px_toland=float(np.median(e[m_])) if m_.any() else np.nan, f3_ends_net=float((Se[:k_ + 1] == 1).any()))
    if not mem: pickle.dump(cache, open(cp, 'wb'))
    rows = [cache.get(k) or {} for k in keys]
    return pd.DataFrame(rows, columns=COLS).astype(float)
