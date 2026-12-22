"""Physics-fit 3D shuttle flight between two hits.
Model: dv/dt = g - (g / VT^2) |v| v  (quadratic drag; shuttle terminal speed VT ~ 6.7 m/s), RK4 at the video rate.
Unknowns p0, v0 (6). Cost: reprojection error (px) of the tracked shuttle in each visible frame + soft prior that the
flight starts at the hit point (shuttle pixel back-projected onto the vertical plane through the hitter's feet)."""
import numpy as np
from scipy.optimize import least_squares
import camera
G, VT = 9.81, 6.7
MULTI = False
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

def fit(cam, uv, vis, dt, p_hit, p_end=None, w_prior=30.0, w_end=10.0, fix_start=False):
    """uv: (n,2) tracked pixels from the hit frame to the next hit; vis: (n,) bool. p_hit: 3D prior for the start;
    p_end: 3D prior for the end point (next hit point) or None. Returns dict(P (n,3), rms_px, p0, v0)."""
    n = len(uv); T = (n - 1) * dt
    v_init = ((p_end - p_hit) / max(T, dt) if p_end is not None else np.zeros(3)) + np.array([0, 0, 0.5 * G * T])
    def res(x):
        P = simulate(x[:3], x[3:], n, dt); q = camera.project(cam, P)
        r = [((q - uv)[vis]).ravel(), w_prior * (x[:3] - p_hit)]
        if p_end is not None: r.append(w_end * (P[-1] - p_end))
        return np.concatenate(r)
    lo = np.r_[p_hit[:2] - 1.0, 0.05, -110, -110, -110]; hi = np.r_[p_hit[:2] + 1.0, 3.8, 110, 110, 110]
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

def fit_joint(cam, segs, dt, w_prior=3.0, w_join=40.0):
    """Whole-rally refit: flight k starts at contact c_k with velocity v_k; the end of flight k must meet c_{k+1}
    (the next hitter's contact). segs: list of dict(uv, vis, p_hit, p0, v0) from the per-flight fits, in order, each
    flight's uv running from its hit to the next hit (inclusive). The last flight has no join. Contacts keep a weak
    prior to the hitter-plane point. Returns list of P arrays."""
    K = len(segs); n = [len(s['uv']) for s in segs]
    x0 = np.concatenate([np.r_[s['p0'], s['v0']] for s in segs])
    def unpack(x): return x.reshape(K, 6)
    def res(x):
        X = unpack(x); r = []
        for k, s in enumerate(segs):
            P = simulate(X[k, :3], X[k, 3:], n[k], dt); q = camera.project(cam, P)
            r.append(((q - s['uv'])[s['vis']]).ravel()); r.append(w_prior * (X[k, :3] - s['p_hit']))
            if k + 1 < K and s.get('joins', True): r.append(w_join * (P[-1] - X[k + 1, :3]))
            if s.get('end_target') is not None: r.append(w_join * (P[-1] - s['end_target']))   # joins a flight kept fixed
        return np.concatenate(r)
    lo = np.concatenate([np.r_[s['p_hit'][:2] - 1.5, 0.05, -110, -110, -110] for s in segs])
    hi = np.concatenate([np.r_[s['p_hit'][:2] + 1.5, 3.8, 110, 110, 110] for s in segs])
    sol = least_squares(res, np.clip(x0, lo + 1e-6, hi - 1e-6), loss='soft_l1', f_scale=8.0, max_nfev=150, bounds=(lo, hi))
    X = unpack(sol.x); return [simulate(X[k, :3], X[k, 3:], n[k], dt) for k in range(K)]
