"""Full pinhole camera from the court homography (square pixels, principal point at image centre, no skew):
solve focal f from the orthonormality of the first two rotation columns, then R, t. World frame (metres):
X across the court (0..6.1, left doubles line), Y along (0 far baseline .. 13.4 near baseline), Z up."""
import numpy as np
U = 300 / 6.1
FIT = False   # True: fit f, R, t jointly to the court plane (fit_court); False: closed-form f from the homography (old)

def ground_h(H):
    """H: image px -> court units. Returns G: world (X,Y,1) metres -> image px."""
    A = np.array([[U, 0, 25], [0, U, 150], [0, 0, 1.0]])   # metres -> court units
    return np.linalg.inv(H) @ A

def calibrate(H, w=1280, h=720):
    if FIT:
        c = fit_court(H, w, h)
        if c is not None: return c
    return calibrate_closed(H, w, h)

def calibrate_closed(H, w=1280, h=720):
    G = ground_h(H); cx, cy = w / 2, h / 2
    g = np.linalg.inv(np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1.0]])) @ G   # remove principal point
    h1, h2 = g[:, 0], g[:, 1]
    # r1.r2 = 0 -> (h1x h2x + h1y h2y)/f^2 + h1z h2z = 0 ; |r1|=|r2| -> (h1x^2+h1y^2-h2x^2-h2y^2)/f^2 + h1z^2-h2z^2 = 0
    c = []
    a = h1[0] * h2[0] + h1[1] * h2[1]; b = h1[2] * h2[2]
    if abs(b) > 1e-12 and -a / b > 0: c.append(np.sqrt(-a / b))
    a2 = h1[0] ** 2 + h1[1] ** 2 - h2[0] ** 2 - h2[1] ** 2; b2 = h1[2] ** 2 - h2[2] ** 2
    if abs(b2) > 1e-12 and -a2 / b2 > 0: c.append(np.sqrt(-a2 / b2))
    f = float(np.median(c)) if c else 1.2 * w
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    M = np.linalg.inv(K) @ G; lam = 2 / (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1]))
    r1, r2, t = M[:, 0] * lam, M[:, 1] * lam, M[:, 2] * lam
    r3 = np.cross(r1, r2)
    R = np.c_[r1, r2, r3]; Uu, _, Vt = np.linalg.svd(R); R = Uu @ Vt
    if (R @ np.array([0, 0, 1.0]))[1] > 0 and False: pass
    # camera must be above the floor: C = -R^T t must have Z > 0; flip Z axis sign convention if not
    C = -R.T @ t
    if C[2] < 0: R[:, 2] *= -1; C = -R.T @ t
    return dict(K=K, R=R, t=t, C=C, f=f, f_candidates=c)

def project(cam, P):
    P = np.atleast_2d(P); x = (cam['K'] @ (cam['R'] @ P.T + cam['t'][:, None])).T; return x[:, :2] / x[:, 2:3]

def floor_at(cam, uv, z=0.0):
    """Court point (x, y metres) under the pixel's ray where it reaches height z (e.g. an ankle ~8 cm above the floor)."""
    C = cam['C']; d = ray(cam, uv); s = (z - C[2]) / d[2]; return (C + s * d)[:2]

def ray(cam, uv):
    """Unit ray direction in world for pixel uv, from camera centre C."""
    d = cam['R'].T @ np.linalg.inv(cam['K']) @ np.array([uv[0], uv[1], 1.0]); return d / np.linalg.norm(d)

_GX, _GY = np.meshgrid(np.linspace(0, 6.1, 7), np.linspace(0, 13.4, 9)); _GP = np.c_[_GX.ravel(), _GY.ravel(), np.zeros(_GX.size)]
_fit_cache = {}
def fit_court(H, w=1280, h=720, f0s=(1200, 1800, 2500, 3300, 4200)):
    """Pinhole camera (square pixels, principal point at the image centre) fitted by least squares to the court plane as
    the homography maps it: focal f, rotation, translation, camera above the floor. The closed-form f from the
    homography is ill-conditioned for broadcast views (two estimates up to 4x apart; their median put the 1.524 m net at
    1.82 m on median); this fit has <1 px ground error and puts the net tape and posts on the real ones in the video
    (checked by eye on all 75 matches). R may be improper (det -1): the court axes are left-handed seen from the camera."""
    key = H.tobytes()
    if key in _fit_cache: return _fit_cache[key]
    import cv2
    from scipy.optimize import least_squares
    G = ground_h(H); q = (G @ np.c_[_GP[:, :2], np.ones(len(_GP))].T).T; q = q[:, :2] / q[:, 2:]
    best = None
    for s in (1, -1):
        Fz = np.diag([1.0, 1.0, s])
        def mk(x):
            K = np.array([[x[6], 0, w / 2], [0, x[6], h / 2], [0, 0, 1.0]]); R = cv2.Rodrigues(x[:3])[0] @ Fz
            return dict(K=K, R=R, t=x[3:6].copy(), C=-R.T @ x[3:6], f=float(x[6]))
        def res(x): return (project(mk(x), _GP) - q).ravel()
        for f0 in f0s:
            c0 = calibrate_closed_f(H, f0, w, h); R0 = c0['R'] @ Fz
            if np.linalg.det(R0) < 0: continue
            sol = least_squares(res, np.r_[cv2.Rodrigues(R0)[0].ravel(), c0['t'], f0], method='lm', max_nfev=2000)
            cam = mk(sol.x); e = float(np.sqrt((res(sol.x) ** 2).reshape(-1, 2).sum(1).mean()))
            if cam['C'][2] > 0 and 300 < cam['f'] < 10000 and (best is None or e < best['ground_px'] - 1e-6): best = dict(cam, ground_px=e)
    _fit_cache[key] = best; return best

def calibrate_closed_f(H, f, w=1280, h=720):
    """R, t from the homography for a given f (start point for fit_court)."""
    G = ground_h(H); K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]]); M = np.linalg.inv(K) @ G
    lam = 2 / (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1])); r1, r2, t = M[:, 0] * lam, M[:, 1] * lam, M[:, 2] * lam
    R = np.c_[r1, r2, np.cross(r1, r2)]; Uu, _, Vt = np.linalg.svd(R); R = Uu @ Vt; C = -R.T @ t
    if C[2] < 0: R[:, 2] *= -1; C = -R.T @ t
    return dict(K=K, R=R, t=t, C=C, f=f)
