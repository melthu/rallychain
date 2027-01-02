"""Robust court detection (classical CV). Uses the prototype's court model, refine() and score(), but finds candidate
lines with relaxed Hough on a dilated line mask and searches far/near baseline x left/right sideline combinations.
Returns H: image px -> ShuttleSet court units."""
import os, sys, itertools, numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'video'))
import court
from court import line_mask, refine, score, CORNERS_U, _isect, _fit, background, draw, to_court  # noqa: F401

def _clusters(segs, key, tol):
    k = key(segs); o = np.argsort(k); out = []
    for i in o:
        if out and k[i] - k[out[-1][-1]] < tol: out[-1].append(i)
        else: out.append([i])
    res = []
    for c in out:
        s = segs[c]; L = np.hypot(s[:, 2] - s[:, 0], s[:, 3] - s[:, 1]).sum()
        res.append((L, _fit(np.vstack([s[:, :2], s[:, 2:]]))))
    return res

def floor_mask(img):
    """Court floor: the colour of the lower-middle of the (player-free) background, closed over its lines, convex hull."""
    h, w = img.shape[:2]; hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    patch = hsv[int(.55 * h):int(.8 * h), int(.35 * w):int(.65 * w)].reshape(-1, 3)
    h0 = np.median(patch[:, 0]); s0 = np.median(patch[:, 1])
    dh = np.abs(hsv[..., 0].astype(int) - h0); dh = np.minimum(dh, 180 - dh)
    fl = ((dh < 10) & (hsv[..., 1] > 0.4 * s0)).astype(np.uint8)
    fl = cv2.morphologyEx(fl, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(fl)
    if n < 2: return np.ones((h, w), np.uint8)
    k = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA]); ys, xs = np.nonzero(lab == k)
    hull = cv2.convexHull(np.c_[xs, ys].astype(np.int32)); out = np.zeros((h, w), np.uint8); cv2.fillConvexPoly(out, hull, 1)
    return cv2.dilate(out, np.ones((21, 21), np.uint8))

def line_mask2(img, fl, local=False):
    """Court lines relative to the floor's own brightness (works in dim halls): thin, brighter and less saturated than floor."""
    hls = cv2.cvtColor(img, cv2.COLOR_BGR2HLS); L = hls[..., 1].astype(np.float32)
    S = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 1].astype(np.float32)  # HSV saturation: HLS saturation blows up to 255 on near-white pixels
    inside = fl > 0; Lf = np.median(L[inside]); Sf = np.median(S[inside])
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, np.ones((9, 9))) > max(12, 0.15 * Lf)
    if local:  # relative to local floor brightness (unevenly lit halls)
        Lloc = cv2.medianBlur(L.astype(np.uint8), 31).astype(np.float32); m = th & (L > Lloc + 0.25 * (255 - Lloc))
    else: m = th & (L > Lf + 0.35 * (255 - Lf))
    m = m & (S < 0.8 * Sf + 20) & inside
    return (m * 255).astype(np.uint8)

def fscore(H, m, band=3):
    """F1 of model lines vs line pixels: recall = model lines covered (score), precision = line pixels explained by the model.
    Precision stops half-court and shrunken fits that cover only part of the painted lines."""
    R = score(H, m, band); Hi = np.linalg.inv(H); lm = np.zeros_like(m)
    for a, b in court.model_segments():
        q = cv2.perspectiveTransform(np.float32([[a, b]]), Hi)[0]
        if np.isfinite(q).all() and np.abs(q).max() < 1e5: cv2.line(lm, tuple(q[0].astype(int)), tuple(q[1].astype(int)), 255, 2 * band + 1)
    P = ((m > 0) & (lm > 0)).sum() / max(1, (m > 0).sum())
    return 2 * R * P / (R + P + 1e-9)

def detect(img, top_k=6):
    fl = floor_mask(img); ms = [line_mask2(img, fl), line_mask2(img, fl, local=True)]; mu = ms[0] | ms[1]; out = []
    for m in ms:
        for sc, H in _detect1(img, m, top_k): out.append((fscore(H, mu), H))
    if not out: return np.eye(3), 0.0
    sc, H = max(out, key=lambda t: t[0]); return H, sc

def _detect1(img, m, top_k):
    h, w = img.shape[:2]
    md = cv2.dilate(m, np.ones((3, 3), np.uint8))
    segs = cv2.HoughLinesP(md, 1, np.pi / 360, 40, minLineLength=w // 25, maxLineGap=25)
    segs = segs.reshape(-1, 4).astype(np.float64)
    ang = np.degrees(np.arctan2(segs[:, 3] - segs[:, 1], segs[:, 2] - segs[:, 0])) % 180
    hor = segs[(ang < 6) | (ang > 174)]; sl = segs[(ang > 20) & (ang < 160)]
    H_ = _clusters(hor, lambda s: (s[:, 1] + s[:, 3]) / 2, 5)
    H_ = sorted(H_, key=lambda t: -t[0])[:2 * top_k]
    ymid = lambda l: (l[1] + l[3]) / 2  # noqa: E731
    yc = np.median([ymid(l) for _, l in H_])
    xat = lambda s, y: s[:, 0] + (y - s[:, 1]) * (s[:, 2] - s[:, 0]) / (s[:, 3] - s[:, 1] + 1e-9)  # noqa: E731
    S_ = _clusters(sl, lambda s: xat(s, yc), 10)
    S_ = sorted(S_, key=lambda t: -t[0])[:2 * top_k]
    xs = lambda l: xat(np.array([l]), yc)[0]  # noqa: E731
    cands = []
    for (_, far), (_, near) in itertools.combinations(sorted(H_, key=lambda t: ymid(t[1])), 2):
        if ymid(near[1] if False else near) - ymid(far) < h * 0.2: continue
        for (_, a), (_, b) in itertools.combinations(S_, 2):
            left, right = (a, b) if xs(a) < xs(b) else (b, a)
            if xs(right) - xs(left) < w * 0.2: continue
            c = np.float32([_isect(far, left), _isect(far, right), _isect(near, left), _isect(near, right)])
            if not np.isfinite(c).all(): continue
            H0 = cv2.getPerspectiveTransform(c, CORNERS_U); sc = score(H0, m)
            cands.append((sc, H0))
    return [(None, refine(H0, m)) for _, H0 in sorted(cands, key=lambda t: -t[0])[:5]]
