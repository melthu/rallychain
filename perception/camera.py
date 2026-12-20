"""Full pinhole camera from the court homography (square pixels, principal point at image centre, no skew):
solve focal f from the orthonormality of the first two rotation columns, then R, t. World frame (metres):
X across the court (0..6.1, left doubles line), Y along (0 far baseline .. 13.4 near baseline), Z up."""
import numpy as np
U = 300 / 6.1

def ground_h(H):
    """H: image px -> court units. Returns G: world (X,Y,1) metres -> image px."""
    A = np.array([[U, 0, 25], [0, U, 150], [0, 0, 1.0]])   # metres -> court units
    return np.linalg.inv(H) @ A

def calibrate(H, w=1280, h=720):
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

def ray(cam, uv):
    """Unit ray direction in world for pixel uv, from camera centre C."""
    d = cam['R'].T @ np.linalg.inv(cam['K']) @ np.array([uv[0], uv[1], 1.0]); return d / np.linalg.norm(d)
