"""Court detection -> homography into ShuttleSet's court frame (x 25..325, y 150..810, net y=480,
~2.03 cm/unit; y=150 is the far baseline in the image).
Classical CV: white-line mask -> Hough segments -> outermost baselines/sidelines -> 4 corners -> refine
by fitting all court-model lines (iterative closest-line). Works on a median background frame so players
do not occlude lines."""
import cv2, numpy as np

DEBUG = False
U = 300 / 6.1  # units per metre
def m2u(xm, ym): return 25 + xm * U, 150 + ym * U
XS = [0, 0.46, 3.05, 5.64, 6.1]              # sidelines (m from left doubles line)
YS = [0, 0.76, 4.72, 6.7, 8.68, 12.64, 13.4]  # baselines, long/short service, net
def model_segments():
    seg = []
    for x in [0, 0.46, 5.64, 6.1]: seg.append((m2u(x, 0), m2u(x, 13.4)))
    seg.append((m2u(3.05, 0), m2u(3.05, 4.72))); seg.append((m2u(3.05, 8.68), m2u(3.05, 13.4)))
    for y in [0, 0.76, 4.72, 8.68, 12.64, 13.4]: seg.append((m2u(0, y), m2u(6.1, y)))
    return seg
CORNERS_U = np.float32([m2u(0, 0), m2u(6.1, 0), m2u(0, 13.4), m2u(6.1, 13.4)])  # UL UR DL DR

def background(video, n=40):
    cap = cv2.VideoCapture(video); N = int(cap.get(7)); fr = []
    for i in np.linspace(0, N - 1, n).astype(int):
        cap.set(1, i); ok, f = cap.read()
        if ok: fr.append(f)
    return np.median(np.stack(fr), 0).astype(np.uint8)

def line_mask(img):
    hls = cv2.cvtColor(img, cv2.COLOR_BGR2HLS)
    white = (hls[..., 1] > 170) & (hls[..., 2] < 90)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    tophat = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, np.ones((9, 9))) > 25  # thin bright structures
    return ((white & tophat) * 255).astype(np.uint8)

def _isect(l1, l2):
    (x1, y1, x2, y2), (x3, y3, x4, y4) = l1, l2
    d = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    a, b = x1 * y2 - y1 * x2, x3 * y4 - y3 * x4
    return np.array([(a * (x3 - x4) - (x1 - x2) * b) / d, (a * (y3 - y4) - (y1 - y2) * b) / d])

def _fit(pts):  # total least squares line through points -> (x1,y1,x2,y2)
    pts = np.asarray(pts, np.float64); c = pts.mean(0); _, _, vt = np.linalg.svd(pts - c); d = vt[0]
    return (*(c - 500 * d), *(c + 500 * d))

def detect(img):
    """Returns 3x3 H mapping image pixels -> ShuttleSet court units, plus diagnostics."""
    h, w = img.shape[:2]; m = line_mask(img)
    segs = cv2.HoughLinesP(m, 1, np.pi / 360, 60, minLineLength=w // 12, maxLineGap=8).reshape(-1, 4).astype(np.float64)
    ang = np.degrees(np.arctan2(segs[:, 3] - segs[:, 1], segs[:, 2] - segs[:, 0])) % 180
    hor = segs[(ang < 8) | (ang > 172)]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    def greenish(x, y):
        x = int(np.clip(x, 0, w - 1)); y = int(np.clip(y, 0, h - 1)); hh, ss, _ = hsv[y, x]
        return 35 <= hh <= 95 and ss > 60
    def court_line(sg, off=4):  # court lines have court-coloured (green) floor right below them
        xs_ = np.linspace(sg[0], sg[2], 7)[1:-1]; ys_ = np.linspace(sg[1], sg[3], 7)[1:-1]
        return np.mean([any(greenish(x, y + o) for o in range(3, 12)) for x, y in zip(xs_, ys_)]) > 0.6
    pass  # (green filter disabled; combo scoring decides)
    sl = segs[(ang > 25) & (ang < 155)]
    # horizontal: cluster by y at image centre; take extreme long clusters -> baselines
    ymid = (hor[:, 1] + hor[:, 3]) / 2; length = np.hypot(hor[:, 2] - hor[:, 0], hor[:, 3] - hor[:, 1])
    top = hor[ymid < np.percentile(ymid, 50)]; bot = hor[ymid >= np.percentile(ymid, 50)]
    def extreme(s, key, pick):
        k = key(s); v = pick(k); c = s[np.abs(k - v) < 6]
        return _fit(np.vstack([c[:, :2], c[:, 2:]]))
    # cluster horizontal segments by mid-y
    ym = (hor[:, 1] + hor[:, 3]) / 2; order = np.argsort(ym); clusters = []
    for i in order:
        if clusters and ym[i] - ym[clusters[-1][-1]] < 4: clusters[-1].append(i)
        else: clusters.append([i])
    lines = [_fit(np.vstack([hor[c][:, :2], hor[c][:, 2:]])) for c in clusters]
    ys_ = [ym[c].mean() for c in clusters]
    far_c = [l for l, y in zip(lines, ys_) if y < np.median(ys_)][:4]
    near_c = [l for l, y in zip(lines, ys_) if y >= np.median(ys_)][-3:]
    yc = (np.mean(ys_[:1]) + np.mean(ys_[-1:])) / 2
    xat = (sl[:, 0] + (yc - sl[:, 1]) * (sl[:, 2] - sl[:, 0]) / (sl[:, 3] - sl[:, 1] + 1e-9))
    L = sl[np.abs(xat - xat.min()) < 8]; R = sl[np.abs(xat - xat.max()) < 8]
    left = _fit(np.vstack([L[:, :2], L[:, 2:]])); right = _fit(np.vstack([R[:, :2], R[:, 2:]]))
    best = None
    for far in far_c:
        for near in near_c:
            corners = np.float32([_isect(far, left), _isect(far, right), _isect(near, left), _isect(near, right)])
            H = refine(cv2.getPerspectiveTransform(corners, CORNERS_U), m)
            sc = score(H, m)
            if DEBUG: print(round(far[1]+far[3])//2, round(near[1]+near[3])//2, round(sc, 3))
            if best is None or sc > best[0]: best = (sc, H, corners)
    sc, H, corners = best
    return H, corners, m

def refine(H, mask, iters=5, band=6):
    """Snap: sample points along every model line, project to image, find nearest mask pixel along normal,
    re-fit homography to all correspondences (robust)."""
    ys, xs = np.nonzero(mask); 
    if len(xs) == 0: return H
    from scipy.spatial import cKDTree
    tree = cKDTree(np.c_[xs, ys])
    Hi = np.linalg.inv(H)
    for _ in range(iters):
        src, dst = [], []
        for (a, b) in model_segments():
            for t in np.linspace(0.02, 0.98, 40):
                p = np.array([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), 1])
                q = Hi @ p; q = q[:2] / q[2]
                d, j = tree.query(q)
                if d < band: src.append([xs[j], ys[j]]); dst.append(p[:2])
        if len(src) < 20: break
        Hn, inl = cv2.findHomography(np.float32(src), np.float32(dst), cv2.RANSAC, 3.0)
        if Hn is None: break
        H = Hn; Hi = np.linalg.inv(H)
    return H

def score(H, mask, band=3):
    Hi = np.linalg.inv(H); d = cv2.dilate(mask, np.ones((2 * band + 1, 2 * band + 1)))
    hit = n = 0
    for (a, b) in model_segments():
        for t in np.linspace(0.02, 0.98, 60):
            q = Hi @ np.array([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), 1]); x, y = int(q[0] / q[2]), int(q[1] / q[2])
            n += 1
            if 0 <= y < mask.shape[0] and 0 <= x < mask.shape[1] and d[y, x]: hit += 1
    return hit / n

def to_court(H, x, y):
    p = H @ np.vstack([x, y, np.ones_like(x)]); return p[0] / p[2], p[1] / p[2]

def draw(img, H, color=(0, 0, 255)):
    out = img.copy(); Hi = np.linalg.inv(H)
    for (a, b) in model_segments():
        P = cv2.perspectiveTransform(np.float32([[a, b]]), Hi)[0].astype(int)
        cv2.line(out, tuple(P[0]), tuple(P[1]), color, 2)
    return out
