"""Verified 'no shuttle' TrackNet training sequences: runs of 8 frames that the camera score puts clearly off the main
camera (scene corr < NEG_CORR: close-ups, crowd, replays from other angles), all labelled vis=0. Written into the same
format as tn_export_hard.py (f/<frame>.jpg 512x288, labels.csv, meta.json starts), merged into an existing match dir.
  python reconstruction/tn_neg.py <hard_dir> <scene.npy> <rallies.mp4> <match> [n_seq]"""
import os, sys, json, numpy as np, pandas as pd, cv2
from PIL import Image
W_, H_, SEQ, NEG_CORR = 512, 288, 8, 0.5

def run(hard, scene, clip, match, n_seq=40, seed=0):
    sc = np.load(scene); d = f'{hard}/{match}'; os.makedirs(f'{d}/f', exist_ok=True)
    L = pd.read_csv(f'{d}/labels.csv') if os.path.exists(f'{d}/labels.csv') else pd.DataFrame(columns=['frame', 'x', 'y', 'vis'])
    meta = json.load(open(f'{d}/meta.json')) if os.path.exists(f'{d}/meta.json') else dict(match=match, starts=[], seq=SEQ, hard=True)
    used = set(L.frame.astype(int)); off = sc < NEG_CORR
    starts = [s for s in range(0, len(sc) - SEQ, SEQ) if off[s:s + SEQ].all() and not used & set(range(s, s + SEQ))]
    rng = np.random.default_rng(seed); pick = sorted(int(s) for s in rng.choice(starts, min(n_seq, len(starts)), replace=False))
    want = {s + k for s in pick for k in range(SEQ)}; cap = cv2.VideoCapture(clip); k = 0; last = max(want)
    while k <= last and cap.grab():
        if k in want: Image.fromarray(cap.retrieve()[1][..., ::-1]).resize((W_, H_)).save(f'{d}/f/{k}.jpg', quality=92)
        k += 1
    new = pd.DataFrame(dict(frame=sorted(want), x=np.nan, y=np.nan, vis=0))
    pd.concat([L, new]).to_csv(f'{d}/labels.csv', index=False)
    meta['starts'] = sorted(meta['starts'] + pick); meta['neg_starts'] = pick; json.dump(meta, open(f'{d}/meta.json', 'w'))
    return len(pick)

if __name__ == '__main__': print(run(*sys.argv[1:5], *map(int, sys.argv[5:6])))
