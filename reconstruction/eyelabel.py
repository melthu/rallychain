"""By-eye shuttle labels for tracker gaps. make(match) writes sheets of 3 panels each; a panel is a 256x192 crop (x3, grid
every 32 px) of the anchor frame next to a time-coded motion composite of +-7 frames (blue before, red = the anchor frame,
yellow/green after). Claude answers per panel with crop coordinates "x,y", "out" (shuttle not in the picture) or "?".
merge(match, answers) adds them as label 'eye' / 'none' and re-fills the gaps around them.
python reconstruction/eyelabel.py make <match> [--max 40]"""
import os, sys, json, numpy as np, pandas as pd, cv2
sys.path.insert(0, os.path.dirname(__file__))
import framefeat, shuttle_labels as SL
CW, CH, Z = 256, 192, 3

def anchors(L, min_run=3, every=6):
    lab = L.label.values; seg = (L.set * 1000 + L.rally).values; out = []; i = 0
    while i < len(L):
        if lab[i] == 'unk':
            j = i
            while j < len(L) and lab[j] == 'unk' and seg[j] == seg[i]: j += 1
            if j - i >= min_run:
                k = max(1, int(round((j - i) / every)))
                out += [(int(i + (j - i) * (q + .5) / k), i, j) for q in range(k)]
            i = j
        else: i += 1
    return out

def _centre(L, a, i, j):
    x, y = L.x.values, L.y.values; ok = np.isfinite(x)
    lft = np.where(ok[:i])[0]; rgt = np.where(ok[j:])[0] + j
    pts = [(x[k], y[k], abs(k - a)) for k in ([lft[-1]] if len(lft) else []) + ([rgt[0]] if len(rgt) else [])]
    if not pts: return 640, 360
    w = np.array([1 / (1 + p[2]) for p in pts]); return float(np.dot(w, [p[0] for p in pts]) / w.sum()), float(np.dot(w, [p[1] for p in pts]) / w.sum())

def _grid(im):
    im = cv2.resize(im, (CW * Z, CH * Z), interpolation=cv2.INTER_NEAREST)
    for g in range(0, CW, 32): cv2.line(im, (g * Z, 0), (g * Z, CH * Z - 1), (0, 160, 0), 1); cv2.putText(im, str(g), (g * Z + 2, 12), 0, .4, (0, 255, 0), 1)
    for g in range(0, CH, 32): cv2.line(im, (0, g * Z), (CW * Z - 1, g * Z), (0, 160, 0), 1); cv2.putText(im, str(g), (2, g * Z + 12), 0, .4, (0, 255, 0), 1)
    return im

def make(match, nmax=40, seed=0, out=None):
    W = f'{framefeat.WORK}/{match}'; L = pd.read_csv(f'{W}/shuttle_labels.csv')
    A = anchors(L); rng = np.random.default_rng(seed)
    if len(A) > nmax: A = [A[k] for k in sorted(rng.choice(len(A), nmax, replace=False))]
    out = out or f'{W}/eye'; os.makedirs(out, exist_ok=True)
    need = sorted({t for a, _, _ in A for t in range(a - 8, a + 9)}); cap = cv2.VideoCapture(f'{W}/rallies.mp4')
    Fr = {}; k = 0; ni = 0
    while ni < len(need):
        ok = cap.grab()
        if not ok: break
        if k == need[ni]:
            _, f = cap.retrieve(); Fr[k] = f; ni += 1
        k += 1
    gray = {k: cv2.cvtColor(v, cv2.COLOR_BGR2GRAY).astype(np.int16) for k, v in Fr.items()}
    key, panels = [], []
    for n, (a, i, j) in enumerate(A):
        if any(t not in gray for t in range(a - 8, a + 9)): continue
        cx, cy = _centre(L, a, i, j); x0 = int(np.clip(cx - CW / 2, 0, 1280 - CW)); y0 = int(np.clip(cy - CH / 2, 0, 720 - CH))
        comp = np.zeros((CH, CW, 3), np.uint8)
        def mot(s): return np.minimum(np.abs(gray[s] - gray[s - 1]), np.abs(gray[s + 1] - gray[s]))[y0:y0 + CH, x0:x0 + CW] > 18
        for s in range(a - 7, a + 8):
            if s == a: continue
            comp[mot(s)] = (255, int(120 + 15 * (s - a + 7)), 0) if s < a else (0, 255, int(255 - 25 * (s - a)))
        comp[mot(a)] = (0, 0, 255)
        left = _grid(Fr[a][y0:y0 + CH, x0:x0 + CW].copy()); right = _grid(comp)
        p = cv2.hconcat([left, right]); cv2.putText(p, f'#{len(key)}', (CW * Z - 40, CH * Z - 8), 0, .6, (255, 255, 255), 2)
        panels.append(p); key.append(dict(id=len(key), frame=a, run0=i, run1=j, x0=x0, y0=y0))
    for s in range(0, len(panels), 3):
        cv2.imwrite(f'{out}/sheet{s // 3:02d}.jpg', cv2.vconcat(panels[s:s + 3] + [np.zeros_like(panels[0])] * (3 - len(panels[s:s + 3]))))
    pd.DataFrame(key).to_csv(f'{out}/key.csv', index=False); return len(key), out

def merge(match, answers):
    """answers: {id: 'x,y' | 'out' | '?'} in crop coordinates."""
    W = f'{framefeat.WORK}/{match}'; L = pd.read_csv(f'{W}/shuttle_labels.csv'); K = pd.read_csv(f'{W}/eye/key.csv').set_index('id')
    for i, a in answers.items():
        r = K.loc[int(i)]
        if a == 'out': L.loc[r.frame, ['label', 'x', 'y']] = ['none', np.nan, np.nan]
        elif a != '?':
            u, v = map(float, a.split(',')); L.loc[r.frame, ['label', 'x', 'y']] = ['eye', r.x0 + u, r.y0 + v]
    known = L.label.isin(['ok', 'eye', 'interp']).values; seg = (L.set * 1000 + L.rally).values
    xi, yi, m = SL.fill(L.x.values, L.y.values, known, seg); m &= (L.label == 'unk').values
    L.loc[m, 'x'], L.loc[m, 'y'], L.loc[m, 'label'] = xi[m].round(1), yi[m].round(1), 'interp'
    L.to_csv(f'{W}/shuttle_labels.csv', index=False); json.dump(answers, open(f'{W}/eye/answers.json', 'w')); return L.label.value_counts().to_dict()

if __name__ == '__main__':
    if sys.argv[1] == 'make': print(make(sys.argv[2], int(sys.argv[4]) if len(sys.argv) > 4 else 40))
