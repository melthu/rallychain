"""Export TrackNet fine-tune sequences around single eye-labelled frames (hard cases: long gaps, high lifts, junk
detections). Each label gives one 8-frame sequence with the labelled frame at a random position; the other 7 frames are
unlabelled (vis = -1, masked out of the loss by tn_train.py). Same on-disk format as tn_export.py.
python reconstruction/tn_export_hard.py <labels.csv: match,frame,X,Y> <out dir> <match>=<rallies.mp4> ..."""
import os, sys, json, numpy as np, pandas as pd, cv2
from PIL import Image
W_, H_, SEQ = 512, 288, 8

def export(match, vid, lab, out, seed=0):
    rng = np.random.default_rng(seed); lab = lab[lab.match == match].sort_values('frame')
    starts = sorted(max(0, int(f) - int(rng.integers(0, SEQ))) for f in lab.frame)
    frames = sorted({s + k for s in starts for k in range(SEQ)}); o = f'{out}/{match}'; os.makedirs(f'{o}/f', exist_ok=True)
    def rs(f): return np.array(Image.fromarray(f[..., ::-1]).resize((W_, H_)))
    cap = cv2.VideoCapture(vid); n = int(cap.get(7)); want = set(frames); med = []; step = max(1, n // 1800); k = 0
    while True:   # sequential read: seeking lands on the wrong frame in these mp4s
        if not cap.grab(): break
        if k in want or k % step == 0:
            _, f = cap.retrieve()
            if k in want: cv2.imwrite(f'{o}/f/{k}.jpg', rs(f)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 97])
            if k % step == 0: med.append(f[::2, ::2])
        k += 1
    m = cv2.resize(np.median(np.array(med), 0).astype(np.uint8), (1280, 720), interpolation=cv2.INTER_LINEAR)
    cv2.imwrite(f'{o}/median.png', rs(m)[..., ::-1])
    L = pd.DataFrame(dict(frame=frames, x=0.0, y=0.0, vis=-1)).set_index('frame')
    for r in lab.itertuples(): L.loc[r.frame, ['x', 'y', 'vis']] = [round(r.X * W_ / 1280, 2), round(r.Y * H_ / 720, 2), 1]
    L.reset_index().to_csv(f'{o}/labels.csv', index=False)
    json.dump(dict(match=match, starts=starts, seq=SEQ, n_frames=len(frames), n_labels=len(lab), hard=True), open(f'{o}/meta.json', 'w'))
    return len(starts), len(frames)

if __name__ == '__main__':
    lab = pd.read_csv(sys.argv[1])
    for a in sys.argv[3:]:
        m, v = a.split('=', 1); print(m, export(m, v, lab, sys.argv[2]), flush=True)
