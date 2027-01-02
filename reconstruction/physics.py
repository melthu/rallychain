"""Physics-fit 3D shuttle flight between two hits.
Model: dv/dt = g - (g / VT^2) |v| v  (quadratic drag; shuttle terminal speed VT ~ 6.7 m/s), RK4 at the video rate.
Unknowns p0, v0 (6). Cost: reprojection error (px) of the tracked shuttle in each visible frame + soft prior that the
flight starts at the hit point (shuttle pixel back-projected onto the vertical plane through the hitter's feet)."""
import numpy as np
from scipy.optimize import least_squares
import camera
G, VT = 9.81, 6.7
MULTI = False
FLOOR_W = 0.0   # >0: penalty (px per m) on flight points below the floor up to the last tracked frame
DIR = False   # direction bound on the start velocity (see fit)   # multi-start fit (see fit)

def simulate(p0, v0, n, dt):
    P = np.zeros((n, 3)); p, v = np.array(p0, float), np.array(v0, float)
    def acc(v): return np.array([0, 0, -G]) - (G / VT ** 2) * np.linalg.norm(v) * v
    for i in range(n):
        P[i] = p
        k1v = acc(v); k1p = v
        k2v = acc(v + 0.5 * dt * k1v); k2p = v + 0.5 * dt * k1v
        k3v = acc(v + 0.5 * dt * k2v); k3p = v + 0.5 * dt * k2v
        k4v = acc(v + dt * k3v); k4p = v + dt * k3v
        p = p + dt / 6 * (k1p + 2 * k2p + 2 * k3p + k4p); v = v + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
    return P

def plane_point(cam, uv, feet_xy):
    """Back-project pixel onto the vertical plane through feet_xy facing the camera (normal = horizontal camera dir)."""
    C = cam['C']; d = camera.ray(cam, uv); n = np.array([feet_xy[0] - C[0], feet_xy[1] - C[1], 0.0]); n /= np.linalg.norm(n)
    s = n @ (np.array([feet_xy[0], feet_xy[1], 0]) - C) / (n @ d); return C + s * d

CONTACT_W = 0.0   # >0: soft penalty (px per m) on a contact farther than REACH_HI from the hitter's wrist (3D body at the hit frame only)
CONTACT_PW = 1.0   # with a wrist: the hitter-plane start prior is scaled by this (0 = the reach prior replaces it)
REACH_HI = 0.75   # m: wrist to string-bed centre 0.6 plus about half the head
def _contact(c, wrist): return np.r_[CONTACT_W * max(0.0, np.min(np.linalg.norm(np.reshape(wrist, (-1, 3)) - c, axis=1)) - REACH_HI)]   # wrist: (3,) or (k,3), nearest counts
def fit(cam, uv, vis, dt, p_hit, p_end=None, w_prior=30.0, w_end=10.0, fix_start=False, wrist=None):
    """uv: (n,2) tracked pixels from the hit frame to the next hit; vis: (n,) bool. p_hit: 3D prior for the start;
    p_end: 3D prior for the end point (next hit point) or None. Returns dict(P (n,3), rms_px, p0, v0)."""
    n = len(uv); T = (n - 1) * dt
    v_init = ((p_end - p_hit) / max(T, dt) if p_end is not None else np.zeros(3)) + np.array([0, 0, 0.5 * G * T])
    def res(x):
        P = simulate(x[:3], x[3:], n, dt); q = camera.project(cam, P)
        r = [((q - uv)[vis]).ravel(), w_prior * pw * (x[:3] - p_hit)]
        if p_end is not None: r.append(w_end * (P[-1] - p_end))
        if FLOOR_W: r.append(FLOOR_W * np.minimum(0.0, P[:last + 1, 2]))
        if CONTACT_W and wrist is not None: r.append(_contact(x[:3], wrist))
        return np.concatenate(r)
    last = int(np.nonzero(vis)[0].max()) if np.any(vis) else n - 1
    withw = bool(CONTACT_W) and wrist is not None; pw = CONTACT_PW if withw else 1.0
    cxy = np.reshape(wrist, (-1, 3)).mean(0)[:2] if withw and CONTACT_PW < 1 else p_hit[:2]   # search box around the hand when the plane prior is weakened
    lo = np.r_[cxy - 1.0, 0.05, -110, -110, -110]; hi = np.r_[cxy + 1.0, 3.8, 110, 110, 110]
    if fix_start:   # shared contact with the previous flight: the start point is given, only the launch velocity is free
        lo[:3] = p_hit - 0.03; hi[:3] = p_hit + 0.03
    if DIR:   # a stroke sends the shuttle toward the opponent's side: the court-length velocity must point at the net
        to = np.sign(6.7 - p_hit[1])
        if to < 0: hi[4] = 1.0
        elif to > 0: lo[4] = -1.0
    inits = [v_init]
    if MULTI:   # the single upward guess falls into wrong-depth minima (e.g. a soft drop fitted as a floor-level shot):
        to = np.sign(6.7 - p_hit[1]) or 1.0   # also try shots toward the other side at several speeds and elevations
        for sp in (6, 12, 25, 45):
            for el in (-0.35, 0.0, 0.35, 0.8):
                for az in (-0.3, 0.0, 0.3):
                    inits.append(sp * np.array([np.sin(az) * np.cos(el), to * np.cos(az) * np.cos(el), np.sin(el)]))
    best = None
    for vi in inits:
        x0 = np.clip(np.r_[p_hit, np.clip(vi, -100, 100)], lo + 1e-6, hi - 1e-6)
        sol = least_squares(res, x0, loss='soft_l1', f_scale=8.0, max_nfev=300 if vi is v_init else 60, bounds=(lo, hi))
        if best is None or sol.cost < best.cost: best = sol
    if best is not sol and MULTI: best = least_squares(res, best.x, loss='soft_l1', f_scale=8.0, max_nfev=300, bounds=(lo, hi))
    sol = best
    P = simulate(sol.x[:3], sol.x[3:], n, dt); q = camera.project(cam, P)
    e = np.linalg.norm(q - uv, axis=1)[vis]
    return dict(P=P, rms_px=float(np.sqrt(np.mean(e ** 2))) if len(e) else float('nan'), med_px=float(np.median(e)) if len(e) else float('nan'),
                p0=sol.x[:3], v0=sol.x[3:], speed0=float(np.linalg.norm(sol.x[3:])))

JOINT_BOX, JOINT_ZMIN, JOINT_WPRIOR, JOINT_SIDE = 1.5, 0.2, 10.0, 0.3   # contact box, floor, prior weight, own-side margin (adopted 2026-12-24)
try: from scipy.optimize._numdiff import _compute_absolute_step, _adjust_scheme_to_bounds; FASTJAC = True
except ImportError: FASTJAC = False
# fit_joint: block-wise forward differences (a flight's unknowns move only its own and the previous flight's residuals); same steps as scipy's '2-point'
def _fd_steps(x0, f0, lo, hi):
    h = _compute_absolute_step(None, x0, f0, '2-point'); return _adjust_scheme_to_bounds(x0, h, 1, '1-sided', lo, hi)[0]
NET_MARGIN = 0.05   # adopted 2026-12-26; m: the net penalty starts this far above the tape (an answered shot clears the tape, not just touches it)
NET_W = 100.0   # soft penalty (px-equivalent per metre) when a flight answered by the opponent crosses below the net
def net_h(x): return 1.524 + 0.026 * min(1.0, abs(x - 3.05) / 3.05)   # contact box around the hitter-plane point, lowest contact, prior weight
def fit_joint(cam, segs, dt, w_prior=None, w_join=40.0):
    w_prior = JOINT_WPRIOR if w_prior is None else w_prior
    """Whole-rally refit: flight k starts at contact c_k with velocity v_k; the end of flight k must meet c_{k+1}
    (the next hitter's contact). segs: list of dict(uv, vis, p_hit, p0, v0) from the per-flight fits, in order, each
    flight's uv running from its hit to the next hit (inclusive). The last flight has no join. Contacts keep a weak
    prior to the hitter-plane point. Returns list of P arrays."""
    K = len(segs); n = [len(s['uv']) for s in segs]
    x0 = np.concatenate([np.r_[s['p0'], s['v0']] for s in segs])
    def unpack(x): return x.reshape(K, 6)
    def block(X, k):   # residual pieces of flight k (reprojection, contact prior, join to the next contact, net)
        s = segs[k]; P = simulate(X[k, :3], X[k, 3:], n[k], dt); q = camera.project(cam, P)
        pw = CONTACT_PW if (CONTACT_W and s.get('wrist') is not None) else 1.0
        r = [((q - s['uv'])[s['vis']]).ravel(), w_prior * s.get('wp', 1.0) * pw * (X[k, :3] - s['p_hit'])]
        if k + 1 < K and s.get('joins', True): r.append(w_join * (P[-1] - X[k + 1, :3]))
        if s.get('end_target') is not None: r.append(w_join * (P[-1] - s['end_target']))   # joins a flight kept fixed
        if CONTACT_W and s.get('wrist') is not None: r.append(_contact(X[k, :3], s['wrist']))
        if NET_W and s.get('answered'):   # the opponent hit the next shot, so this flight cleared the net
            y = P[:, 1]; c = np.where(np.diff(np.sign(y - 6.7)) != 0)[0]
            if len(c):
                a, b = P[c[0]], P[c[0] + 1]; t = (6.7 - a[1]) / (b[1] - a[1]) if b[1] != a[1] else 0.0; q = a + t * (b - a)
                r.append(np.r_[NET_W * max(0.0, net_h(q[0]) + NET_MARGIN - q[2])])
            else: r.append(np.r_[0.0])
        return np.concatenate(r)
    def res(x):
        X = unpack(x); return np.concatenate([block(X, k) for k in range(K)])
    def jac(x):   # the same forward differences scipy's '2-point' takes, but a step in flight k's unknowns only
        X = unpack(x); B = [block(X, k) for k in range(K)]; f0 = np.concatenate(B)   # re-evaluates flights k-1 and k
        off = np.cumsum([0] + [len(b) for b in B]); h = _fd_steps(x, f0, lo, hi); J = np.zeros((len(f0), len(x)))
        for j in range(len(x)):
            k = j // 6; x1 = x.copy(); x1[j] = x[j] + h[j]; dx = x1[j] - x[j]; X1 = unpack(x1)
            for kk in (k - 1, k):
                if kk >= 0: J[off[kk]:off[kk + 1], j] = (block(X1, kk) - B[kk]) / dx
        return J
    jopt = dict(jac=jac) if FASTJAC else {}
    lo = np.concatenate([np.r_[s['p_hit'][:2] - JOINT_BOX, s.get('zlo', JOINT_ZMIN), -110, -110, -110] for s in segs])   # zlo/zhi: a seg's own contact height bounds (serve)
    hi = np.concatenate([np.r_[s['p_hit'][:2] + JOINT_BOX, s.get('zhi', 3.8), 110, 110, 110] for s in segs])
    if JOINT_SIDE:   # a contact stays on the hitter's side of the net
        for k, s in enumerate(segs):
            if s['p_hit'][1] > 6.7: lo[6 * k + 1] = max(lo[6 * k + 1], 6.7 + JOINT_SIDE)
            else: hi[6 * k + 1] = min(hi[6 * k + 1], 6.7 - JOINT_SIDE)
            if lo[6 * k + 1] >= hi[6 * k + 1]: lo[6 * k + 1], hi[6 * k + 1] = sorted((lo[6 * k + 1], hi[6 * k + 1]))[0] - 0.5, sorted((lo[6 * k + 1], hi[6 * k + 1]))[1] + 0.5
    sol = least_squares(res, np.clip(x0, lo + 1e-6, hi - 1e-6), loss='soft_l1', f_scale=8.0, max_nfev=150, bounds=(lo, hi), **jopt)
    if NET_W:   # near-net hits: also start from the other reading (contact further back, launched steeper) and keep the cheaper fit
        x1 = x0.copy(); alt = False
        for k, s in enumerate(segs):
            if s.get('answered') and abs(s['p_hit'][1] - 6.7) < 2.5:
                o = 6 * k; away = np.sign(s['p_hit'][1] - 6.7); x1[o + 1] = s['p_hit'][1] + away * 0.8; x1[o + 2] = max(x1[o + 2], 0.6)
                x1[o + 5] = abs(x1[o + 5]) + 4.0; alt = True
        if alt:
            s2 = least_squares(res, np.clip(x1, lo + 1e-6, hi - 1e-6), loss='soft_l1', f_scale=8.0, max_nfev=150, bounds=(lo, hi), **jopt)
            if s2.cost < sol.cost: sol = s2
    X = unpack(sol.x); return [simulate(X[k, :3], X[k, 3:], n[k], dt) for k in range(K)]

def simulate_end(p0, v0, n, dt):
    """Last shot of a rally: ballistic flight that stops in the net (then drops straight down on the hitter's side)
    or on the floor (then stays there). Returns (P (n,3), state per frame: 0 flight, 1 falling from the net, 2 at rest)."""
    P = np.zeros((n, 3)); S = np.zeros(n, int); p, v = np.array(p0, float), np.array(v0, float); st = 0
    def acc(v): return np.array([0, 0, -G]) - (G / VT ** 2) * np.linalg.norm(v) * v
    for i in range(n):
        P[i] = p; S[i] = st
        if st == 2: continue
        k1v = acc(v); k1p = v
        k2v = acc(v + 0.5 * dt * k1v); k2p = v + 0.5 * dt * k1v
        k3v = acc(v + 0.5 * dt * k2v); k3p = v + 0.5 * dt * k2v
        k4v = acc(v + dt * k3v); k4p = v + dt * k3v
        q = p + dt / 6 * (k1p + 2 * k2p + 2 * k3p + k4p); w = v + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
        if st == 0 and (p[1] - 6.7) * (q[1] - 6.7) < 0:
            t = (6.7 - p[1]) / (q[1] - p[1]); c = p + t * (q - p)
            if c[2] < net_h(c[0]): q = np.r_[c[0], 6.7 - 0.05 * np.sign(q[1] - p[1]), c[2]]; w = np.zeros(3); st = 1
        if st == 1: w[:2] = 0; q[:2] = p[:2]
        if q[2] <= 0: q[2] = 0; w = np.zeros(3); st = 2
        p, v = q, w
    return P, S

def fit_last(cam, uv, vis, dt, p_hit, w_prior=30.0, box=1.0):
    """Fit the rally's last shot with simulate_end: the track may run into the net or come to rest on the floor."""
    n = len(uv); to = np.sign(6.7 - p_hit[1]) or 1.0
    def res(x):
        P, _ = simulate_end(x[:3], x[3:], n, dt); q = camera.project(cam, P)
        return np.concatenate([((q - uv)[vis]).ravel(), w_prior * (x[:3] - p_hit)])
    lo = np.r_[p_hit[:2] - box, 0.05, -110, -110, -110]; hi = np.r_[p_hit[:2] + box, 3.8, 110, 110, 110]
    if to < 0: hi[4] = -1.0   # a stroke sends the shuttle toward the net at 1 m/s or more
    else: lo[4] = 1.0
    best = None
    for sp in (6, 12, 25, 45):
        for el in (-0.35, 0.0, 0.35, 0.8):
            for az in (-0.3, 0.0, 0.3):
                vi = sp * np.array([np.sin(az) * np.cos(el), to * np.cos(az) * np.cos(el), np.sin(el)])
                x0 = np.clip(np.r_[p_hit, vi], lo + 1e-6, hi - 1e-6)
                sol = least_squares(res, x0, loss='soft_l1', f_scale=8.0, max_nfev=40, bounds=(lo, hi))
                if best is None or sol.cost < best.cost: best = sol
    sol = least_squares(res, best.x, loss='soft_l1', f_scale=8.0, max_nfev=300, bounds=(lo, hi))
    P, S = simulate_end(sol.x[:3], sol.x[3:], n, dt); q = camera.project(cam, P); e = np.linalg.norm(q - uv, axis=1)[vis]
    return dict(P=P, S=S, rms_px=float(np.sqrt(np.mean(e ** 2))) if len(e) else float('nan'), med_px=float(np.median(e)) if len(e) else float('nan'),
                p0=sol.x[:3], v0=sol.x[3:], speed0=float(np.linalg.norm(sol.x[3:])))
