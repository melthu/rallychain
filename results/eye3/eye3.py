"""Blind random in-play eye set: random main-camera frames from the held-out clips, no tracker output used.
For each frame: <id>_f.jpg = the frame (1280x720, grid every 160 px labelled), <id>_m.jpg = motion map (max of |f-f-2|, |f+2-f|) same grid."""
import numpy as np, pandas as pd, cv2, json, sys
S = '/private/tmp/claude-501/s/362201318868'; O = f'{S}/vis/eye3'
M = {'viktoraxelsenshiyuqiallenglandopen2020quarterfinals': 'axsh', 'ratchanokintanonpusarlavsindhutoyotathailandopen2021quarterfinals': 'ratp'}
def grid(im):
    for x in range(160, 1280, 160): cv2.line(im, (x, 0), (x, 719), (0, 255, 255), 1); cv2.putText(im, str(x), (x + 3, 14), 0, 0.45, (0, 255, 255), 1)
    for y in range(160, 720, 160): cv2.line(im, (0, y), (1279, y), (0, 255, 255), 1); cv2.putText(im, str(y), (3, y - 3), 0, 0.45, (0, 255, 255), 1)
    return im
key = []
for m, short in M.items():
    sc = np.load(f'{S}/vis/scene_{m}.npy'); n = len(sc); rng = np.random.default_rng(7)
    old = set(pd.read_csv(f'{S}/vis/eyeset/key.csv').query('name == @m').frame) | set(pd.read_csv(f'{S}/vis/eyeset2/key.csv').query('name == @m').frame)
    cand = [i for i in range(3, n - 3) if sc[i] >= 0.85 and all(abs(i - o) > 10 for o in old)]
    pick = sorted(rng.choice(cand, 60, replace=False)); need = {p + d for p in pick for d in (-2, 0, 2)}
    cap = cv2.VideoCapture(f'{S}/vis/dl/{m}/{m}/{m}/rallies.mp4'); k = 0; F = {}
    while k <= max(need) and cap.grab():
        if k in need: F[k] = cap.retrieve()[1]
        k += 1
    for p in pick:
        g = [cv2.cvtColor(F[p + d], cv2.COLOR_BGR2GRAY).astype(int) for d in (-2, 0, 2)]
        mot = np.minimum(np.abs(g[1] - g[0]), np.abs(g[2] - g[1])); mot = np.clip(mot * 4, 0, 255).astype(np.uint8)
        i = len(key); cv2.imwrite(f'{O}/{i:03d}_f.jpg', grid(F[p].copy()), [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(f'{O}/{i:03d}_m.jpg', grid(cv2.cvtColor(mot, cv2.COLOR_GRAY2BGR)), [cv2.IMWRITE_JPEG_QUALITY, 90]); key.append(dict(id=i, name=m, frame=int(p)))
pd.DataFrame(key).to_csv(f'{O}/key.csv', index=False); print(len(key))
