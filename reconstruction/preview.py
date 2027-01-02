"""Short by-eye check clip for a match: 2 rallies with court fit, shuttle trail and skeletons (no labels needed).
Written to data/checks/preview/<match>.mp4 while the rally clip still exists."""
import sys, os, numpy as np, pandas as pd, cv2
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [f'{ROOT}/reconstruction', f'{ROOT}/video']
import court
SK = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]

def run(m, n_rallies=2):
    W = f'{ROOT}/data/work/{m}'; out = f'{ROOT}/data/checks/preview'; os.makedirs(out, exist_ok=True)
    fm = pd.read_csv(f'{W}/framemap.csv'); b = pd.read_csv(f'{W}/rallies_ball.csv').set_index('Frame'); P = np.load(f'{W}/pose.npz'); H = np.load(f'{W}/H.npy'); Hi = np.linalg.inv(H)
    keys = fm[['set', 'rally']].drop_duplicates().values; pick = keys[[len(keys) // 3, 2 * len(keys) // 3]][:n_rallies]
    cap_path = f'{W}/rallies.mp4'; cap = cv2.VideoCapture(cap_path); fps = cap.get(5)
    tmp = f'{out}/{m}.tmp.mp4'; vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*'mp4v'), fps, (1280, 720))
    for s, r in pick:
        idx = np.where((fm.set == s) & (fm.rally == r))[0]; cap = cv2.VideoCapture(cap_path); [cap.grab() for _ in range(int(idx[0]))]; trail = []  # frame-accurate: OpenCV seeking is not
        for i in idx:
            ok, f = cap.read()
            if not ok: break
            for (p0, p1) in court.model_segments():
                q = cv2.perspectiveTransform(np.float32([[p0, p1]]), Hi)[0].astype(int); cv2.line(f, tuple(q[0]), tuple(q[1]), (0, 0, 220), 1)
            if i in b.index and b.Visibility.get(i, 0) > 0: trail.append((int(b.X[i]), int(b.Y[i])))
            else: trail.append(None)
            pts = [t for t in trail[-12:] if t]
            for k in range(1, len(pts)): cv2.line(f, pts[k - 1], pts[k], (0, 230, 255), 2)
            if pts and trail[-1]: cv2.circle(f, pts[-1], 6, (0, 230, 255), 2)
            for sl, col in [(0, (255, 160, 60)), (1, (60, 160, 255))]:
                kp = P['kp'][i, sl]
                if not np.isfinite(kp[0, 0]): continue
                for u, v in SK:
                    if kp[u, 2] > 0.3 and kp[v, 2] > 0.3: cv2.line(f, tuple(kp[u, :2].astype(int)), tuple(kp[v, :2].astype(int)), col, 2)
            cv2.putText(f, f'{m[:60]}  set {s} rally {r}', (10, 700), 0, 0.6, (255, 255, 255), 2)
            vw.write(f)
    vw.release()
    os.system(f'ffmpeg -v error -y -i {tmp} -vf scale=960:-2 -c:v libx264 -crf 28 -preset veryfast -pix_fmt yuv420p {out}/{m}.mp4 && rm {tmp}')

if __name__ == '__main__': run(sys.argv[1])
