"""Shuttle tracking with pretrained TrackNetV2 (PyTorch port by ChgygLin, weights converted from the
official TF2 release). Usage: python video/shuttle.py VIDEO OUT.csv
Expects TRACKNET_DIR (default ~/ext/TrackNetV2-pytorch) holding models/tracknet.py and tf2torch/track.pt."""
import os, sys, cv2, numpy as np, torch, pandas as pd
TN = os.environ.get('TRACKNET_DIR', os.path.expanduser('~/ext/TrackNetV2-pytorch'))
sys.path.insert(0, TN)
from models.tracknet import TrackNet  # noqa

def track(video, out_csv, H=288, W=512, thr=0.5):
    torch.set_num_threads(os.cpu_count())
    m = TrackNet(); m.load_state_dict(torch.load(f'{TN}/tf2torch/track.pt', map_location='cpu')); m.eval()
    cap = cv2.VideoCapture(video); w = cap.get(3); h = cap.get(4)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok: break
        frames.append(cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), (W, H)))
    rows = []
    n = len(frames)
    with torch.no_grad():
        for s in range(0, n, 3):
            idx = [min(s + k, n - 1) for k in range(3)]
            x = torch.from_numpy(np.concatenate([frames[i] for i in idx], 2)).permute(2, 0, 1).float()[None] / 255
            p = m(x)[0].numpy()
            for k in range(3):
                if s + k >= n: break
                hm = p[k]; mx = float(hm.max())
                if mx < thr: rows.append((s + k, 0, np.nan, np.nan, mx)); continue
                mask = (hm > thr).astype(np.uint8)
                nl, lab, st, cen = cv2.connectedComponentsWithStats(mask)
                j = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
                cx, cy = cen[j]
                rows.append((s + k, 1, cx * w / W, cy * h / H, mx))
    df = pd.DataFrame(rows, columns=['frame', 'visible', 'x', 'y', 'conf'])
    df.to_csv(out_csv, index=False); return df

if __name__ == '__main__':
    track(sys.argv[1], sys.argv[2])
