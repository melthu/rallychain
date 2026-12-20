"""Clock alignment between a downloaded video and the labelled one (uploads can be trimmed or padded).
Coarse: 1 fps 32x18 thumbnails of the whole video; the main broadcast court view = biggest k-means cluster; pick the
shift (seconds) that puts the most gold stroke times inside court-view seconds. Only stroke *times* are used, as a clock
reference; the output is one constant offset per match. Writes nothing; returns (offset_frames_at_video_fps, score)."""
import subprocess, numpy as np
from sklearn.cluster import KMeans

def thumbs(video, w=32, h=18):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', video, '-vf', f'fps=1,scale={w}:{h}', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h * w * 3).astype(np.float32) / 255

def court_seconds(T, k=8):
    km = KMeans(k, n_init=4, random_state=0).fit(T); lab = km.labels_
    main = np.bincount(lab).argmax(); d = np.linalg.norm(T - km.cluster_centers_[main], axis=1)
    thr = np.percentile(d[lab == main], 95)
    return d <= thr

def offset(video, gold_seconds, search=900):
    T = thumbs(video); ok = court_seconds(T); n = len(ok)
    gs = np.asarray(gold_seconds); best = (-1, 0)
    for s in range(-search, search + 1):
        t = np.round(gs + s).astype(int); inside = (t >= 0) & (t < n)
        sc = (ok[t[inside]].sum()) / len(gs)
        if sc > best[0]: best = (sc, s)
    s0 = 0; t = np.round(gs).astype(int); inside = (t >= 0) & (t < n); sc0 = ok[t[inside]].sum() / len(gs)
    return best[1], best[0], sc0

def coarse(video, gold_seconds, search=900, k=10):
    """Court view = biggest of k clusters of 64x36 1-fps thumbnails. Returns (shift_s, score, score_at_0)."""
    T = thumbs(video, 64, 36); km = KMeans(k, n_init=4, random_state=0).fit(T); ok = km.labels_ == np.bincount(km.labels_).argmax()
    gs = np.asarray(gold_seconds); n = len(ok)
    def sc(s):
        t = np.round(gs + s).astype(int); i = (t >= 0) & (t < n); return ok[t[i]].sum() / len(gs)
    res = [(sc(s), s) for s in range(-search, search + 1)]; best = max(res)
    return best[1], best[0], sc(0)

def fine(turn, src_frames, gold_frames, search=45):
    """turn: per-frame shuttle direction-change magnitude on the cut clip; src_frames: source frame of each clip frame;
    gold_frames: gold hit frames already in source-video frames (coarse offset applied). Returns delta frames."""
    idx = {f: i for i, f in enumerate(src_frames)}
    t = np.nan_to_num(turn); t = t / (np.percentile(t, 99) + 1e-9)
    best = (-1, 0)
    for d in range(-search, search + 1):
        v = [t[idx[f + d]] for f in gold_frames if (f + d) in idx]
        if v:
            s = float(np.mean(np.minimum(v, 1)))
            if s > best[0]: best = (s, d)
    return best[1], best[0]
