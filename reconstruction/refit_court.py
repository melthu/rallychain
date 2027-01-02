"""Refit the court on a cached background (bg.jpg) and recompute player feet (court units) from cached keypoints.
python reconstruction/refit_court.py <match>"""
import sys, os, numpy as np, cv2
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [f'{ROOT}/reconstruction', f'{ROOT}/video']
import court2, court
m = sys.argv[1]; W = f'{ROOT}/data/work/{m}'
bg = cv2.imread(f'{W}/bg.jpg'); H, sc = court2.detect(bg)
np.save(f'{W}/H.npy', H); open(f'{W}/court_score.txt', 'w').write(f'{sc:.4f}'); cv2.imwrite(f'{W}/court.jpg', court.draw(bg, H))
P = dict(np.load(f'{W}/pose.npz')); kp, box = P['kp'], P['box']; feet = np.full(kp.shape[:2] + (2,), np.nan, np.float32)
for s in (0, 1):
    ank = kp[:, s, [15, 16]]; vis = ank[..., 2] > 0.4
    fx = np.where(vis.any(1), np.nansum(ank[..., 0] * vis, 1) / np.maximum(vis.sum(1), 1), (box[:, s, 0] + box[:, s, 2]) / 2)
    fy = np.where(vis.any(1), np.nansum(ank[..., 1] * vis, 1) / np.maximum(vis.sum(1), 1), box[:, s, 3])
    cx, cy = court2.to_court(H, fx, fy); feet[:, s, 0], feet[:, s, 1] = cx, cy
# slot 0 must be the near player (y > 480): swap frames where both say otherwise
sw = (feet[:, 0, 1] < 480) & ~(feet[:, 1, 1] < 480)
for k in ('kp', 'box', 'torso'):
    if k in P: P[k][sw] = P[k][sw][:, ::-1]
feet[sw] = feet[sw][:, ::-1]; P['feet'] = feet
np.savez_compressed(f'{W}/pose.npz', **P); print(m, round(sc, 3), 'swapped', int(sw.sum()))
