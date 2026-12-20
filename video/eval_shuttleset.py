"""Score the video pipeline against ShuttleSet labels for one DEV match video you downloaded yourself.
python video/eval_shuttleset.py --video ~/Downloads/match.mp4 --match <ShuttleSet folder name> --set 1 --rallies 1-10
Refuses the 14 locked test matches. Cuts each rally (first label frame - 1.5 s .. last + 2 s), runs pipeline.py,
matches predicted hits to labelled strokes (+-3 frames), and reports per-field scores in ShuttleSet terms."""
import os, sys, argparse, subprocess, json, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
from rallychain.data import load_strokes, norm_name
import pipeline

def match_hits(pred, gt, tol):
    used, pairs = set(), []
    for i, p in pred.iterrows():
        d = (gt.frame_rel - p.frame_num).abs(); d = d[~d.index.isin(used)]
        if len(d) and d.min() <= tol: j = d.idxmin(); used.add(j); pairs.append((i, j))
    return pairs

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--video', required=True); ap.add_argument('--match', required=True)
    ap.add_argument('--set', type=int, default=1); ap.add_argument('--rallies', default='1-10'); ap.add_argument('--out', default='video_eval')
    ap.add_argument('--model', default=f'{HERE}/results/geom_model.pkl'); ap.add_argument('--frame_offset', type=int, default=0,
                    help='add to label frame_num if your download is trimmed/offset vs the labelled video')
    a = ap.parse_args()
    key = norm_name(a.match)
    test = set(pd.read_csv(f'{ROOT}/splits/test_matches.csv').match)
    if key in test: sys.exit('This is a locked test match. Pick a dev match.')
    d = load_strokes(); d = d[(d.match == key) & (d.set == a.set)]
    lo, hi = map(int, a.rallies.split('-')); fps = float(subprocess.check_output(
        ['ffprobe', '-v', 'error', '-select_streams', 'v', '-show_entries', 'stream=r_frame_rate', '-of', 'csv=p=0', a.video]).decode().strip().split('/')[0]) / \
        float((subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v', '-show_entries', 'stream=r_frame_rate', '-of', 'csv=p=0', a.video]).decode().strip().split('/') + ['1'])[1])
    rows = []
    for r in range(lo, hi + 1):
        gt = d[d.rally == r].copy()
        if gt.empty: continue
        f0 = int(gt.frame_num.min()) + a.frame_offset - int(1.5 * fps); f1 = int(gt.frame_num.max()) + a.frame_offset + int(2 * fps)
        od = f'{a.out}/set{a.set}_rally{r}'; os.makedirs(od, exist_ok=True); clip = f'{od}/clip.mp4'
        if not os.path.exists(clip):
            subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', f'{f0 / fps:.3f}', '-i', a.video, '-frames:v', str(f1 - f0),
                            '-an', '-c:v', 'libx264', '-crf', '18', clip], check=True)
        st = pipeline.run(clip, od, a.model if os.path.exists(a.model) else None)
        gt['frame_rel'] = gt.frame_num + a.frame_offset - f0
        gt['side'] = np.where(gt.player_location_cy < 480, 'far', 'near')
        for tol in [3, 5]:
            pairs = match_hits(st, gt.reset_index(drop=True), tol); g2 = gt.reset_index(drop=True)
            rec = dict(rally=r, tol=tol, n_gt=len(gt), n_pred=len(st), tp=len(pairs))
            if pairs:
                P = st.loc[[i for i, _ in pairs]].reset_index(drop=True); G = g2.loc[[j for _, j in pairs]].reset_index(drop=True)
                rec['hitter_acc'] = (P.player.values == G.side.values).mean()
                rec['frame_mae'] = np.abs(P.frame_num.values - G.frame_rel.values).mean()
                for p, gp in [('player_location', 'player_location'), ('landing', 'landing'), ('opponent_location', 'opponent_location')]:
                    e = np.hypot(P[p + '_x'].values - G[gp + '_cx'].values, P[p + '_y'].values - G[gp + '_cy'].values)
                    rec[p + '_err_cm'] = np.nanmedian(e) * 2.033
                rec['hit_height_acc'] = (P.hit_height.values == G.hit_height.values).mean()
                if 'type_pred' in P: rec['type_acc'] = (P.type_pred.values == G.shot.values).mean()
            rows.append(rec)
    R = pd.DataFrame(rows); R.to_csv(f'{a.out}/eval_rows.csv', index=False)
    for tol, g in R.groupby('tol'):
        tp, ng, npd = g.tp.sum(), g.n_gt.sum(), g.n_pred.sum()
        print(f'tol +-{tol} frames: hit recall {tp / ng:.2f} precision {tp / max(npd, 1):.2f} | exact stroke count {(g.n_gt == g.n_pred).mean():.2f}')
        w = g.tp / g.tp.sum()
        for c in [c for c in g.columns if c.endswith('acc') or c.endswith('_cm') or c == 'frame_mae']:
            print(f'   {c}: {np.nansum(g[c] * w):.2f}')

if __name__ == '__main__': main()
