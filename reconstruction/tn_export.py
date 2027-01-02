"""Export TrackNet fine-tune samples for one match: N_SEQ sequences of 8 consecutive frames whose labels are all known
(ok / interp / eye = shuttle at x,y; none = no shuttle), resized to 512x288 JPEG, plus the match median background
(TrackNetV3 bg_mode 'concat'). Sampling favours hard frames (interp/eye/none, low tracker confidence around hits).
Out: data/tn_ft/<match>/{f/<frame>.jpg, labels.csv, median.jpg, meta.json}.  python reconstruction/tn_export.py <match>..."""
import os, sys, json, numpy as np, pandas as pd, cv2
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
import framefeat
OUT = f'{os.path.dirname(framefeat.WORK)}/tn_ft'; W_, H_ = 512, 288; SEQ = 8; N_SEQ = 260; HARD = 0.5

def export(match, n_seq=N_SEQ, seed=0):
    W = f'{framefeat.WORK}/{match}'; L = pd.read_csv(f'{W}/shuttle_labels.csv'); rng = np.random.default_rng(seed)
    known = L.label.isin(['ok', 'interp', 'eye', 'none']).values; seg = (L.set * 1000 + L.rally).values
    hard = L.label.isin(['interp', 'eye', 'none']).values
    starts = [s for s in range(0, len(L) - SEQ, SEQ // 2) if known[s:s + SEQ].all() and (seg[s:s + SEQ] == seg[s]).all()]
    hs = [s for s in starts if hard[s:s + SEQ].any()]; es = [s for s in starts if not hard[s:s + SEQ].any()]
    nh = min(len(hs), int(n_seq * HARD)); pick = list(rng.choice(hs, nh, replace=False)) if nh else []
    pick += list(rng.choice(es, min(len(es), n_seq - nh), replace=False)); pick = sorted(int(s) for s in pick)
    frames = sorted({s + k for s in pick for k in range(SEQ)})
    out = f'{OUT}/{match}'; os.makedirs(f'{out}/f', exist_ok=True)
    # preprocessing identical to TrackNetV3 inference: PIL (bicubic) resize of RGB frames; median of <=1800 evenly sampled
    # full-resolution frames of the whole clip, then resized
    def rs(f): return np.array(Image.fromarray(f[..., ::-1]).resize((W_, H_)))
    cap = cv2.VideoCapture(f'{W}/rallies.mp4'); n = int(cap.get(7)); want = set(frames); med = []; step = max(1, n // 1800); k = 0
    while True:
        ok = cap.grab()
        if not ok: break
        if k in want or k % step == 0:
            _, f = cap.retrieve()
            if k in want: cv2.imwrite(f'{out}/f/{k}.jpg', rs(f)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 97])
            if k % step == 0: med.append(f[::2, ::2])   # half-res for memory; median then resized like inference
        k += 1
    m = np.median(np.array(med), 0).astype(np.uint8); m = cv2.resize(m, (1280, 720), interpolation=cv2.INTER_LINEAR)
    cv2.imwrite(f'{out}/median.png', rs(m)[..., ::-1])
    lab = L.iloc[frames][['frame', 'x', 'y', 'label']].copy(); lab['vis'] = lab.label.isin(['ok', 'interp', 'eye']).astype(int)
    lab['x'] = (lab.x * W_ / 1280).round(2); lab['y'] = (lab.y * H_ / 720).round(2)
    lab.to_csv(f'{out}/labels.csv', index=False)
    json.dump(dict(match=match, starts=pick, seq=SEQ, n_frames=len(frames), counts=L.label.value_counts().to_dict()), open(f'{out}/meta.json', 'w'))
    return len(pick), len(frames)

if __name__ == '__main__':
    for m in sys.argv[1:]: print(m, export(m))
