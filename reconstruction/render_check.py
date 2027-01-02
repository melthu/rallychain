"""Annotated rally video for eyeballing: court fit (red), shuttle trail (yellow), skeletons, predicted strokes
(white: frame, hitter, type) vs gold (green when it matches, red when it does not).
python reconstruction/render_check.py <match> <pred_csv> <out.mp4> --rallies 1:1,1:2"""
import sys, os, argparse, numpy as np, pandas as pd, cv2
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, f'{ROOT}/reconstruction', f'{ROOT}/video']
import framefeat, court
from rallychain.data import load_strokes
SK = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
ap = argparse.ArgumentParser(); ap.add_argument('match'); ap.add_argument('pred'); ap.add_argument('out'); ap.add_argument('--rallies', default='1:1,1:2,1:3')
a = ap.parse_args(); m = a.match; W = f'{framefeat.WORK}/{m}'
want = [tuple(map(int, x.split(':'))) for x in a.rallies.split(',')]
fm = pd.read_csv(f'{W}/framemap.csv'); b = pd.read_csv(f'{W}/rallies_ball.csv').set_index('Frame'); P = np.load(f'{W}/pose.npz'); H = np.load(f'{W}/H.npy')
ratio, off = framefeat.clock(m)
pred = pd.read_csv(a.pred); g = load_strokes(); g = g[g.match == m]
pred['src'] = (pred.frame * ratio + off).round().astype(int); g = g.assign(src=(g.frame_num * ratio + off).round().astype(int))
cap_path = f'{W}/rallies.mp4'; cap = cv2.VideoCapture(cap_path); fps = cap.get(5)
vw = cv2.VideoWriter(a.out + '.tmp.mp4', cv2.VideoWriter_fourcc(*'mp4v'), fps, (1280, 720))
from rallychain.eval.scorers import match_strokes
for s, r in want:
    idx = np.where((fm.set == s) & (fm.rally == r))[0]
    if not len(idx): continue
    ps = pred[(pred.set == s) & (pred.rally == r)].sort_values('src').reset_index(drop=True); gs = g[(g.set == s) & (g.rally == r)].sort_values('src').reset_index(drop=True)
    mt = dict(match_strokes(list(ps.frame), list(gs.frame_num.astype(int)), 3))
    cap = cv2.VideoCapture(cap_path); [cap.grab() for _ in range(int(idx[0]))]; trail = []  # frame-accurate: OpenCV seeking is not
    for i in idx:
        ok, f = cap.read()
        if not ok: break
        f = court.draw(f, H, (0, 0, 220)) if False else f
        Hi = np.linalg.inv(H)
        for (p0, p1) in court.model_segments():
            q = cv2.perspectiveTransform(np.float32([[p0, p1]]), Hi)[0].astype(int); cv2.line(f, tuple(q[0]), tuple(q[1]), (0, 0, 200), 1)
        if i in b.index and b.Visibility.get(i, 0) > 0: trail.append((int(b.X[i]), int(b.Y[i])))
        trail = trail[-10:]
        for k in range(1, len(trail)): cv2.line(f, trail[k - 1], trail[k], (0, 230, 255), 2)
        for sl, col in [(0, (255, 160, 60)), (1, (60, 160, 255))]:
            kp = P['kp'][i, sl]
            if not np.isfinite(kp[0, 0]): continue
            for u, v in SK:
                if kp[u, 2] > 0.3 and kp[v, 2] > 0.3: cv2.line(f, tuple(kp[u, :2].astype(int)), tuple(kp[v, :2].astype(int)), col, 2)
        src = fm.src_frame.iat[i]
        cv2.rectangle(f, (0, 0), (1280, 100), (0, 0, 0), -1)
        cv2.putText(f, f'set {s} rally {r}  frame {src}', (10, 25), 0, 0.6, (255, 255, 255), 1)
        for k, row in ps.iterrows():
            if 0 <= src - row.src < 25:
                j = mt.get(k); okk = j is not None and gs.hitter[j] == row.hitter and gs.shot[j] == row.type
                cv2.putText(f, f'PRED  {row.hitter.split()[-1]}: {row.type}', (10, 55), 0, 0.8, (80, 255, 80) if okk else (80, 80, 255), 2)
        for j, row in gs.iterrows():
            if 0 <= src - row.src < 25:
                cv2.putText(f, f'GOLD  {row.hitter.split()[-1]}: {row.shot}', (10, 88), 0, 0.8, (220, 220, 220), 2)
        vw.write(f)
vw.release()
os.system(f'ffmpeg -v error -y -i {a.out}.tmp.mp4 -c:v libx264 -crf 26 -preset veryfast -pix_fmt yuv420p {a.out} && rm {a.out}.tmp.mp4')
