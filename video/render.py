"""Visual checks: annotated video (court lines, shuttle trail, players, hit labels) + court diagram of
the extracted strokes in ShuttleSet court units. python video/render.py OUTDIR CLIP"""
import sys, os, numpy as np, pandas as pd, cv2, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import court
COL = {'near': (60, 60, 230), 'far': (230, 230, 230)}

def video(out, clip):
    H = np.load(f'{out}/H.npy'); XY = np.load(f'{out}/track_clean.npy'); st = pd.read_csv(f'{out}/strokes.csv')
    pl = pd.read_csv(f'{out}/players.csv'); cap = cv2.VideoCapture(clip); fps = cap.get(5)
    w, h = int(cap.get(3)), int(cap.get(4)); sc = 1280 / w
    vw = cv2.VideoWriter(f'{out}/annotated.mp4', cv2.VideoWriter_fourcc(*'mp4v'), fps, (1280, int(h * sc)))
    t = 0; label = ''; until = -1
    while True:
        ok, f = cap.read()
        if not ok: break
        f = court.draw(f, H, (0, 200, 255))
        for _, r in pl[pl.frame == t].iterrows():
            cv2.rectangle(f, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), COL[r.side], 2)
        for k in range(max(0, t - 8), t + 1):
            if not np.isnan(XY[k, 0]): cv2.circle(f, (int(XY[k, 0]), int(XY[k, 1])), 3 + (k == t) * 4, (0, 255, 255), -1)
        hit = st[st.frame_num == t]
        if len(hit):
            r = hit.iloc[0]; label = f"#{int(r.ball_round)} {r.player} hits" + (f": {r.type_pred} ({r.type_conf:.0%})" if 'type_pred' in r and isinstance(r.type_pred, str) else '')
            until = t + int(fps * 0.8)
        if t <= until:
            cv2.rectangle(f, (0, 0), (w, int(60 / sc)), (0, 0, 0), -1)
            cv2.putText(f, label, (int(20 / sc), int(42 / sc)), 0, 1.1 / sc, (255, 255, 255), max(1, int(2 / sc)))
        vw.write(cv2.resize(f, (1280, int(h * sc)))); t += 1
    vw.release()
    os.system(f'ffmpeg -v error -y -i {out}/annotated.mp4 -c:v libx264 -crf 26 -pix_fmt yuv420p {out}/annotated_h264.mp4 && mv {out}/annotated_h264.mp4 {out}/annotated.mp4')

def court_plot(out, title='', ax=None):
    st = pd.read_csv(f'{out}/strokes.csv'); own = ax is None
    if own: fig, ax = plt.subplots(figsize=(4.2, 8))
    for (a, b) in court.model_segments(): ax.plot([a[0], b[0]], [a[1], b[1]], color='#888', lw=1)
    ax.plot([25, 325], [480, 480], color='k', lw=2)
    for r in st.itertuples():
        c = '#257de0' if r.player == 'near' else '#f47230'
        ax.annotate('', (r.landing_x, r.landing_y), (r.hit_x, r.hit_y), arrowprops=dict(arrowstyle='->', color=c, lw=1.3, alpha=.8))
        ax.text(r.hit_x, r.hit_y, f'{r.ball_round}', fontsize=7, color=c, ha='center', va='center',
                bbox=dict(boxstyle='circle,pad=0.15', fc='white', ec=c, lw=.8))
        if hasattr(r, 'type_pred') and isinstance(r.type_pred, str):
            ax.text(338, 150 + (r.ball_round - st.ball_round.min()) * 27, f'{r.ball_round}. {r.player} · {r.type_pred}', fontsize=7, color='#191919')
    ax.set_xlim(0, 470); ax.set_ylim(830, 130); ax.set_aspect('equal'); ax.axis('off'); ax.set_title(title, fontsize=9)
    if own: plt.tight_layout(); plt.savefig(f'{out}/court_strokes.png', dpi=130); plt.close()

if __name__ == '__main__':
    video(sys.argv[1], sys.argv[2]); court_plot(sys.argv[1])
