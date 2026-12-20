"""End-to-end: video clip -> ShuttleSet-style stroke table.
python video/pipeline.py CLIP.mp4 OUTDIR [--model video/results/geom_model.pkl]
Steps: court homography (median background) -> TrackNetV2 shuttle -> YOLO pose players -> hits -> strokes
-> shot type from geometry classifier (if a trained model is given)."""
import os, sys, argparse, pickle, numpy as np, pandas as pd, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import court, events

def run(clip, out, model=None, skip_existing=True):
    os.makedirs(out, exist_ok=True)
    n = int(cv2.VideoCapture(clip).get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cv2.VideoCapture(clip).get(cv2.CAP_PROP_FPS)
    if not (skip_existing and os.path.exists(f'{out}/H.npy')):
        bg = court.background(clip); H, corners, _ = court.detect(bg); np.save(f'{out}/H.npy', H)
        cv2.imwrite(f'{out}/court_overlay.jpg', court.draw(bg, H))
    H = np.load(f'{out}/H.npy')
    if not (skip_existing and os.path.exists(f'{out}/shuttle.csv')):
        import shuttle; shuttle.track(clip, f'{out}/shuttle.csv')
    if not (skip_existing and os.path.exists(f'{out}/players.csv')):
        import players; players.run(clip, H, f'{out}/players.csv')
    sh = pd.read_csv(f'{out}/shuttle.csv'); pl = pd.read_csv(f'{out}/players.csv')
    X, Y = events.clean_track(sh, n)
    import hits_dp; hits = hits_dp.detect(X, Y, pl, n)
    st = events.to_strokes(hits, pl, H, X, Y, n)
    st['fps'] = fps
    # a clip that opens with the shuttle already in play starts mid-rally: no serve flag
    if len(st) and st.frame_num.iloc[0] < 0.5 * fps: st['ball_round'] += 1
    if model and len(st):
        from geom_features import featurize
        m = pickle.load(open(model, 'rb'))
        F = featurize(st, fps_scale=30.0 / fps)
        P = m['model'].predict_proba(F[m['features']])
        st['type_pred'] = [m['classes'][i] for i in P.argmax(1)]
        st['type_conf'] = P.max(1)
        st['type_top3'] = [', '.join(m['classes'][j] for j in np.argsort(-p)[:3]) for p in P]
    st.to_csv(f'{out}/strokes.csv', index=False)
    np.save(f'{out}/track_clean.npy', np.c_[X, Y])
    return st

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('clip'); ap.add_argument('out'); ap.add_argument('--model')
    a = ap.parse_args(); print(run(a.clip, a.out, a.model).to_string())
