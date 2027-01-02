"""Held-out by-eye shuttle set for scoring trackers against something other than their own labels.
Panels are made BLIND (no tracker marks): 256x192 crop x3 of the anchor frame + time-coded motion composite (+-7 frames),
same as eyelabel.py. Claude answers 'x,y' (crop px), 'out' (shuttle not in picture / not a court view) or '?'.
Main-camera frames only when a scene score file is given (corr >= 0.85).
Anchors: frames where two tracks disagree (strata lost/gain/far) plus random frames where either sees the shuttle.
  python reconstruction/eyeset.py make <name> <video> <trackA.csv> <trackB.csv> <outdir> [n_dis] [n_rand]
  python reconstruction/eyeset.py score <outdir> <answers.json> <track.csv>...   (hit = within TOL px, or both say 'out')
Never used for training."""
import os, sys, json, numpy as np, pandas as pd, cv2
sys.path.insert(0, os.path.dirname(__file__))
from eyelabel import CW, CH, Z, _grid
TOL = 6

def make(name, vid, ta, tb, out, n_dis=16, n_rand=8, seed=0, scene=None):
    rng = np.random.default_rng(seed); a = pd.read_csv(ta).set_index('Frame'); b = pd.read_csv(tb).set_index('Frame')
    j = a.join(b, how='inner', lsuffix='_a', rsuffix='_b'); va, vb = j.Visibility_a > 0, j.Visibility_b > 0
    d = np.hypot(j.X_a - j.X_b, j.Y_a - j.Y_b); n = len(j)
    ok = (j.index >= 8) & (j.index < n - 8)
    if scene is not None: c = np.load(scene); ok &= np.r_[c, np.zeros(max(0, n - len(c)))][j.index] >= 0.85
    def runs(mask):
        idx = j.index[(mask & ok).values]
        return idx[np.r_[True, np.diff(idx) > 5]] if len(idx) else idx
    strata = {'a_only': runs(va & ~vb), 'b_only': runs(vb & ~va), 'far': runs(va & vb & (d > 20) & (d < 200)), 'rand': runs(va | vb)}
    want = {'a_only': n_dis // 3, 'b_only': n_dis // 3, 'far': n_dis - 2 * (n_dis // 3), 'rand': n_rand}
    A = []
    for s, idx in strata.items():
        for f in rng.choice(idx, min(want[s], len(idx)), replace=False): A.append((int(f), s))
    rng.shuffle(A)
    # read sequentially: cv2 seeking (CAP_PROP_POS_FRAMES) lands on the wrong frame in these mp4s
    need = sorted({t for f, _ in A for t in range(f - 8, f + 9)}); Fr = {}; cap = cv2.VideoCapture(vid); k = 0; ni = 0
    while ni < len(need):
        if not cap.grab(): break
        if k == need[ni]: Fr[k] = cap.retrieve()[1]; ni += 1
        k += 1
    os.makedirs(out, exist_ok=True); key, panels = [], []
    for f, s in A:
        fr = [Fr.get(t) for t in range(f - 8, f + 9)]
        if any(x is None for x in fr): continue
        r = j.loc[f]; pts = [(r.X_a, r.Y_a)] * int(r.Visibility_a > 0) + [(r.X_b, r.Y_b)] * int(r.Visibility_b > 0)
        cx, cy = np.mean(pts, 0); H, W = fr[8].shape[:2]
        x0 = int(np.clip(cx - CW / 2, 0, W - CW)); y0 = int(np.clip(cy - CH / 2, 0, H - CH))
        g = [cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype(np.int16) for x in fr]
        mot = lambda k: (np.minimum(np.abs(g[k] - g[k - 1]), np.abs(g[k + 1] - g[k]))[y0:y0 + CH, x0:x0 + CW] > 18)
        comp = np.zeros((CH, CW, 3), np.uint8)
        for k in range(1, 16):
            if k == 8: continue
            comp[mot(k)] = (255, int(120 + 15 * (k - 1)), 0) if k < 8 else (0, 255, int(255 - 25 * (k - 8)))
        comp[mot(8)] = (0, 0, 255)
        p = cv2.hconcat([_grid(fr[8][y0:y0 + CH, x0:x0 + CW].copy()), _grid(comp)])
        cv2.putText(p, f'#{len(key)}', (CW * Z - 40, CH * Z - 8), 0, .6, (255, 255, 255), 2)
        panels.append(p); key.append(dict(id=len(key), name=name, frame=f, stratum=s, x0=x0, y0=y0))
    for q in range(0, len(panels), 3):
        cv2.imwrite(f'{out}/{name[:20]}_{q // 3:02d}.jpg', cv2.vconcat(panels[q:q + 3] + [np.zeros_like(panels[0])] * (3 - len(panels[q:q + 3]))), [cv2.IMWRITE_JPEG_QUALITY, 85])
    kf = f'{out}/key.csv'; K = pd.DataFrame(key)
    if os.path.exists(kf): K = pd.concat([pd.read_csv(kf)[lambda x: x.name != name], K])
    K.to_csv(kf, index=False); return len(key)

def score(out, answers, *tracks):
    """answers: {name: {id: ans}}; tracks: name=path pairs as 'label:name:path'."""
    K = pd.read_csv(f'{out}/key.csv'); A = json.load(open(answers)); res = {}
    for t in tracks:
        lab, name, path = t.split(':', 2); T = pd.read_csv(path).set_index('Frame')
        for _, r in K[K.name == name].iterrows():
            ans = A[name].get(str(r.id), '?')
            if ans == '?': continue
            tv = T.loc[r.frame]; vis = tv.Visibility > 0
            if ans == 'out': hit = not vis
            else:
                u, v = map(float, ans.split(',')); hit = vis and np.hypot(tv.X - r.x0 - u, tv.Y - r.y0 - v) <= TOL
            res.setdefault(lab, []).append(dict(name=name, id=r.id, stratum=r.stratum, ans=ans, hit=bool(hit)))
    for lab, rows in res.items():
        D = pd.DataFrame(rows); print(lab, 'n', len(D), 'acc', round(D.hit.mean(), 3), D.groupby('stratum').hit.agg(['mean', 'size']).round(2).to_dict('index'))
    return res

if __name__ == '__main__':
    if sys.argv[1] == 'make': print(make(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6], *map(int, sys.argv[7:9]), scene=sys.argv[9] if len(sys.argv) > 9 else None))
    else: score(sys.argv[2], sys.argv[3], *sys.argv[4:])
