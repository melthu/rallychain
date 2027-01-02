"""Per-match reconstruction features, cached so the video can be deleted afterwards.
data/work/<match>/: framemap.csv, rallies_ball.csv (TrackNetV3), H.npy + court.jpg, pose.npz, features.done
python reconstruction/features.py <match> [--keep-video]"""
import os, sys, argparse, subprocess, numpy as np, pandas as pd, cv2
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, f'{ROOT}/video', f'{ROOT}/reconstruction']
import windows, court, court2
TN = f'{ROOT}/data/ext/TrackNetV3'
TEST = set(pd.read_csv(f'{ROOT}/splits/test_matches.csv').match)

def torso(img, k, b):
    sh, hp = k[[5, 6]], k[[11, 12]]
    if (sh[:, 2] > 0.3).all() and (hp[:, 2] > 0.3).all():
        x0, x1 = int(min(sh[:, 0].min(), hp[:, 0].min())), int(max(sh[:, 0].max(), hp[:, 0].max()))
        y0, y1 = int(sh[:, 1].mean()), int(hp[:, 1].mean())
    else:
        x0, x1 = int(b[0] + 0.25 * (b[2] - b[0])), int(b[2] - 0.25 * (b[2] - b[0])); y0, y1 = int(b[1] + 0.2 * (b[3] - b[1])), int(b[1] + 0.5 * (b[3] - b[1]))
    c = img[max(y0, 0):max(y1, y0 + 2), max(x0, 0):max(x1, x0 + 2)]
    if c.size < 12: return np.full(12, np.nan, np.float32)
    lab = cv2.cvtColor(c, cv2.COLOR_BGR2LAB).reshape(-1, 3).mean(0)
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV).reshape(-1, 3); hsv = hsv[hsv[:, 1] > 40]
    h = np.histogram(hsv[:, 0], 9, (0, 180))[0] / max(len(hsv), 1)
    return np.r_[lab / 255, h].astype(np.float32)

def pose(video, H, out, model='yolo11s-pose.pt', imgsz=960, bs=16):
    """Up to 2 players per frame: slot 0 = near, 1 = far. kp (N,2,17,3) image px + conf; feet (N,2,2) court units; NaN = missing."""
    from ultralytics import YOLO
    m = YOLO(f'{ROOT}/data/ext/{model}'); cap = cv2.VideoCapture(video); N = int(cap.get(7))
    KP = np.full((N, 2, 17, 3), np.nan, np.float32); FT = np.full((N, 2, 2), np.nan, np.float32); BX = np.full((N, 2, 4), np.nan, np.float32)
    TO = np.full((N, 2, 12), np.nan, np.float32)  # torso appearance: mean Lab (3) + 9-bin hue histogram, for player identity
    i = 0
    while True:
        fr = []
        for _ in range(bs):
            ok, f = cap.read()
            if not ok: break
            fr.append(f)
        if not fr: break
        for j, r in enumerate(m.predict(fr, imgsz=imgsz, conf=0.15, classes=[0], verbose=False, device=os.environ.get('RC_DEVICE', 'mps'), half=os.environ.get('RC_HALF') == '1')):
            if r.keypoints is None or not len(r.boxes): continue
            kp = r.keypoints.data.cpu().numpy(); bx = r.boxes.xyxy.cpu().numpy(); cf = r.boxes.conf.cpu().numpy()
            best = {}
            for b, k, c in zip(bx, kp, cf):
                ank = k[[15, 16]]; vis = ank[:, 2] > 0.4
                fx, fy = (ank[vis, :2].mean(0) if vis.any() else ((b[0] + b[2]) / 2, b[3]))
                cx, cy = court.to_court(H, np.array([fx]), np.array([fy])); cx, cy = cx[0], cy[0]
                if not (-15 < cx < 365 and 60 < cy < 900): continue
                s = 0 if cy > 480 else 1; sc = c * (b[2] - b[0]) * (b[3] - b[1])
                if s not in best or sc > best[s][0]: best[s] = (sc, k, (cx, cy), b)
            for s, (_, k, ft, b) in best.items():
                KP[i + j, s] = k; FT[i + j, s] = ft; BX[i + j, s] = b
                if (i + j) % 3 == 0: TO[i + j, s] = torso(fr[j], k, b)
        i += len(fr)
    np.savez_compressed(out, kp=KP[:i], feet=FT[:i], box=BX[:i], torso=TO[:i])

def run(match, keep_video=False, clip_only=False):
    assert match not in TEST, 'locked test match'
    from rallychain.data import load_strokes
    W_ = f'{ROOT}/data/work/{match}'; os.makedirs(W_, exist_ok=True); vid = f'{ROOT}/data/videos/{match}.mp4'
    if os.path.exists(f'{W_}/features.done') and not clip_only: return
    if clip_only and os.path.exists(f'{W_}/clip.done'): return
    clip = f'{W_}/rallies.mp4'
    if os.path.exists(f'{W_}/framemap.csv') and not os.path.exists(clip):   # re-download of an earlier match: same windows
        fm = pd.read_csv(f'{W_}/framemap.csv'); Wn = fm.groupby(['set', 'rally']).src_frame.agg(f0='min', f1='max').reset_index().sort_values('f0')
        windows.cut(vid, Wn, clip, f'{W_}/framemap.check.csv')
        assert len(pd.read_csv(f'{W_}/framemap.check.csv')) == len(fm), 'recut differs from the original frame map'
    if not os.path.exists(f'{W_}/framemap.csv'):
        fps = eval(subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v', '-show_entries', 'stream=r_frame_rate', '-of', 'csv=p=0', vid]).decode())
        d = load_strokes(); g = d[d.match == match]
        lab_fps = 30.0 if g.source.iloc[0] == 'ShuttleSet22' else 25.0
        # label frame numbers are at the labelled video's rate; downloads may differ
        import align
        # label fps is not reliable from the source name alone (some ShuttleSet uploads are labelled at 30): keep the better fit
        tries = [(align.coarse(vid, g.frame_num.values / lf), lf) for lf in sorted({lab_fps, 25.0, 30.0})]
        (shift, sc, sc0), lab_fps = max(tries, key=lambda t: t[0][1] - (1e-3 if t[1] != lab_fps else 0))
        if sc0 >= sc - 0.02: shift = 0      # keep the labelled clock unless a shift is clearly better
        open(f'{W_}/align.txt', 'w').write(f'coarse_shift_s {shift} score {sc:.3f} score_at_0 {sc0:.3f}')
        if max(sc, sc0) < 0.8: raise SystemExit(f'alignment failed: court-view score {max(sc, sc0):.2f}')
        off = int(round(shift * fps))
        g = g.assign(frame_num=(g.frame_num * fps / lab_fps).round() + off)
        Wn = windows.windows(g, fps); windows.cut(vid, Wn, clip, f'{W_}/framemap.csv')
        open(f'{W_}/fps.txt', 'w').write(f'{fps} {lab_fps}'); open(f'{W_}/offset.txt', 'w').write(str(off))
    if not os.path.exists(f'{W_}/H.npy'):
        bg = court2.background(clip); cv2.imwrite(f'{W_}/bg.jpg', bg); H, sc = court2.detect(bg); np.save(f'{W_}/H.npy', H); cv2.imwrite(f'{W_}/court.jpg', court.draw(bg, H))
        open(f'{W_}/court_score.txt', 'w').write(f'{sc:.4f}')
        if sc < 0.40: raise SystemExit(f'court fit failed: score {sc:.2f}')
    if clip_only:   # Dec 21 (mel): trackers run on Kaggle; the Mac only cuts the rally clip and fits the court
        open(f'{W_}/clip.done', 'w').write('ok')
        if not keep_video and os.path.exists(vid): os.remove(vid)
        return
    if not os.path.exists(f'{W_}/rallies_ball.csv'):
        subprocess.run([f'{ROOT}/.venv/bin/python', 'predict.py', '--video_file', clip, '--tracknet_file', 'ckpts/TrackNet_best.pt',
                        '--inpaintnet_file', 'ckpts/InpaintNet_best.pt', '--save_dir', W_, '--large_video', '--eval_mode', 'nonoverlap',
                        '--batch_size', '16'], cwd=TN, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if not os.path.exists(f'{W_}/pose.npz'):
        pose(clip, np.load(f'{W_}/H.npy'), f'{W_}/pose.npz')
    try:
        import preview; preview.run(match)
    except Exception as e: print('preview failed', e)
    open(f'{W_}/features.done', 'w').write('ok')
    if not keep_video:  # rally clip is kept (mel, Dec 21: ~3 GB for finetune frames); the full source video goes
        if os.path.exists(vid): os.remove(vid)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('match'); ap.add_argument('--keep-video', action='store_true'); ap.add_argument('--clip-only', action='store_true'); a = ap.parse_args()
    run(a.match, a.keep_video, a.clip_only)
