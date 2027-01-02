"""Side-by-side rally video for checking rally reconstruction by eye: video (left) with the raw tracker shuttle (red), the
cleaned track (green) and the 3D arc projected back into the picture (cyan); 3D rally (right) as a top view and a side
view in metres: shuttle from the raw track's 3D fit (red) and the cleaned track's 3D fit (green), players' feet (white).
Frames are read in order (no seeking). Header: set/rally, seconds into the rally, clip frame, camera (main/other).
python reconstruction/render3d.py <match> <rallies.mp4> <scene.npy> <raw.csv> <clean.csv> <r3d_raw.pkl> <r3d_clean.pkl> <out.mp4> 2:2,2:27"""
import sys, os, pickle, subprocess, numpy as np, pandas as pd, cv2
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [R, f'{R}/reconstruction']
import camera
m, vid, scp, rawp, clp, p_raw, p_cl, out, want = sys.argv[1:10]
want = [tuple(map(int, w.split(':'))) for w in want.split(',')]
W = f'{R}/data/work/{m}'; fm = pd.read_csv(f'{W}/framemap.csv'); cam = camera.calibrate(np.load(f'{W}/H.npy'))
sc = np.load(scp); raw = pd.read_csv(rawp).set_index('Frame'); cl = pd.read_csv(clp).set_index('Frame')
fps = float(open(f'{W}/fps.txt').read().split()[0])
def by_frame(p):
    D, _ = pickle.load(open(p, 'rb')); P3 = {}; feet = {}
    for r in D['rallies']:
        for fl in r['flights']:
            for k, q in enumerate(fl['P']): P3[fl['i0'] + k] = np.array(q)
        for f in r['frames']: feet[f['i']] = [p['feet'] if p else None for p in f['players']]
    return P3, feet
P_raw, feet = by_frame(p_raw); P_cl, _ = by_frame(p_cl)
VW, VH, PW = 960, 540, 520; S = 30   # px per metre in the 3D panel
def top(x, y): return int(30 + x * S), int(20 + y * S)          # court 6.1 x 13.4 m
def side(y, z): return int(250 + (y / 13.4) * 250), int(VH - 40 - z * S * 0.8)
def panel(i, tr_raw, tr_cl):
    p = np.full((VH, PW, 3), 25, np.uint8)
    for a, b in [((0, 0), (6.1, 0)), ((6.1, 0), (6.1, 13.4)), ((6.1, 13.4), (0, 13.4)), ((0, 13.4), (0, 0)), ((0, 6.7), (6.1, 6.7))]:
        cv2.line(p, top(*a), top(*b), (90, 90, 90), 1)
    cv2.line(p, side(0, 0), side(13.4, 0), (90, 90, 90), 1); cv2.line(p, side(6.7, 0), side(6.7, 1.55), (160, 160, 160), 2)
    cv2.putText(p, 'top', (30, 15), 0, .45, (200, 200, 200), 1); cv2.putText(p, 'side (height)', (250, VH - 15), 0, .45, (200, 200, 200), 1)
    for tr, col in [(tr_raw, (60, 60, 230)), (tr_cl, (60, 220, 60))]:
        for j, q in enumerate(tr):
            r = 2 if j < len(tr) - 1 else 5
            cv2.circle(p, top(q[0], q[1]), r, col, -1); cv2.circle(p, side(q[1], q[2]), r, col, -1)
    for f in (feet.get(i) or []):
        if f is not None: cv2.circle(p, top(*f), 6, (240, 240, 240), 2)
    return p
cap = cv2.VideoCapture(vid); tmp = out + '.tmp.mp4'
vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*'mp4v'), fps, (VW + PW, VH))
seg = list(zip(fm.set.values, fm.rally.values)); keep = {i for i, s in enumerate(seg) if s in want}
start = {s: min(i for i, t in enumerate(seg) if t == s) for s in want}
k = 0; hist = {'r': [], 'c': [], 'pr': [], 'pc': []}; last = None
while k <= max(keep):
    if not cap.grab(): break
    if k in keep:
        im = cap.retrieve()[1]; s = seg[k]
        if s != last: hist = {key: [] for key in hist}; last = s
        for key, T in [('r', raw), ('c', cl)]:
            hist[key] = (hist[key] + [(T.loc[k, 'X'], T.loc[k, 'Y']) if T.loc[k, 'Visibility'] > 0 else None])[-12:]
        for key, P3 in [('pr', P_raw), ('pc', P_cl)]:
            hist[key] = (hist[key] + ([P3[k]] if k in P3 else []))[-40:]
        if k in P_cl: cv2.circle(im, tuple(int(v) for v in camera.project(cam, P_cl[k][None])[0]), 16, (255, 255, 0), 2)
        for key, col in [('r', (0, 0, 255)), ('c', (0, 255, 0))]:
            pts = [q for q in hist[key] if q is not None]
            for j, q in enumerate(pts): cv2.circle(im, (int(q[0]), int(q[1])), 3 if j < len(pts) - 1 else 9, col, 2 if key == 'r' else -1 if j < len(pts) - 1 else 2)
        im = cv2.resize(im, (VW, VH)); main = sc[k] >= 0.85
        txt = f'set {s[0]} rally {s[1]}  t={(k - start[s]) / fps:5.2f}s  frame {k}  camera {"main" if main else "OTHER (track ignored)"}'
        cv2.rectangle(im, (0, 0), (VW, 28), (0, 0, 0), -1); cv2.putText(im, txt, (8, 20), 0, .6, (255, 255, 255), 1)
        cv2.putText(im, 'red: raw tracker  green: cleaned  cyan ring: 3D arc projected', (8, VH - 10), 0, .5, (255, 255, 255), 1)
        vw.write(np.hstack([im, panel(k, hist['pr'], hist['pc'])]))
    k += 1
vw.release()
subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', tmp, '-c:v', 'libx264', '-crf', '26', '-preset', 'veryfast', '-pix_fmt', 'yuv420p', out], check=True); os.remove(tmp)
print(out)
