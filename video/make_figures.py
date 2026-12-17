"""Figures for the video-to-data write-up. python video/make_figures.py WORKDIR"""
import sys, os, numpy as np, pandas as pd, cv2, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import events, render
W = sys.argv[1]; OUT = f'{HERE}/figures'
BLUE, ORANGE, GRAY, TXT = '#257de0', '#f47230', '#9c9c9c', '#191919'
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': GRAY,
                     'axes.labelcolor': TXT, 'xtick.color': '#666', 'ytick.color': '#666', 'axes.grid': True,
                     'grid.color': '#eee', 'grid.linewidth': .8})

# 1 court overlays
a = cv2.imread(f'{W}/china/court_overlay.jpg'); b = cv2.imread(f'{W}/japan24/court_overlay.jpg')
b = cv2.resize(b, (a.shape[1], int(b.shape[0] * a.shape[1] / b.shape[1])))
cv2.imwrite(f'{OUT}/1_court_homography.jpg', np.hstack([a[200:], b[200:200 + a.shape[0] - 200]]), [cv2.IMWRITE_JPEG_QUALITY, 85])

# 2 shuttle tracking vs ground truth (China clip)
p = pd.read_csv(f'{W}/china/shuttle.csv'); g = pd.read_csv(f'{W}/china/shuttle_gt.csv')
fig, ax = plt.subplots(figsize=(11, 3.2))
gv = g[g.Ball == 1]; ax.plot(gv.Frame, gv.y * 720, color=GRAY, lw=4, alpha=.5, label='ground truth')
pv = p[p.visible == 1]; ax.plot(pv.frame, pv.y, 'o', ms=2.5, color=BLUE, label='TrackNetV2 (CPU)')
ax.invert_yaxis(); ax.set_xlabel('frame (29.97 fps)'); ax.set_ylabel('shuttle image y (px)')
ax.legend(frameon=False, loc='lower right'); ax.set_title('Shuttle tracking, China Open 2019 clip: 90% precision, 85% recall within 10 px', loc='left', fontsize=10, color=TXT)
plt.tight_layout(); plt.savefig(f'{OUT}/2_shuttle_tracking.png', dpi=140); plt.close()

# 3 hit timeline
gt = pd.read_csv(f'{W}/china/hits_gt.csv'); st = pd.read_csv(f'{W}/china/strokes.csv')
XY = np.load(f'{W}/china/track_clean.npy')
fig, ax = plt.subplots(figsize=(11, 3.6))
ax.plot(XY[:, 1], color=GRAY, lw=1.5)
for r in gt.itertuples():
    ax.axvline(r.frame, color=BLUE if r.side == 'near' else ORANGE, lw=6, alpha=.18 if r.confidence != 'low' else .08)
for r in st.itertuples():
    y = XY[r.frame_num, 1] if not np.isnan(XY[r.frame_num, 1]) else 300
    ax.plot(r.frame_num, y, 'v' if r.player == 'far' else '^', ms=9, color=BLUE if r.player == 'near' else ORANGE, mec='white', mew=1.5)
ax.invert_yaxis(); ax.set_xlabel('frame'); ax.set_ylabel('shuttle image y (px)')
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], color=BLUE, lw=6, alpha=.3, label='hand label: near player hit'),
                   Line2D([], [], color=ORANGE, lw=6, alpha=.3, label='hand label: far player hit'),
                   Line2D([], [], marker='^', ls='', color=BLUE, ms=8, label='detected: near'),
                   Line2D([], [], marker='v', ls='', color=ORANGE, ms=8, label='detected: far')], frameon=False, ncol=4, loc='upper center', bbox_to_anchor=(.5, -.22), fontsize=8)
ax.set_title('Hit detection on one 21-shot rally (bands = my hand labels, triangles = pipeline)', loc='left', fontsize=10, color=TXT)
plt.tight_layout(); plt.savefig(f'{OUT}/3_hit_timeline.png', dpi=140); plt.close()

# 4 geometry -> shot type
r = pd.read_csv(f'{HERE}/results/geom_shot_classifier.csv')
fig, ax = plt.subplots(figsize=(8, 3))
ax.barh(r.config[::-1], r.top1[::-1] * 100, color=BLUE, height=.55)
for i, v in enumerate(r.top1[::-1] * 100): ax.text(v + .5, i, f'{v:.1f}%', va='center', color=TXT, fontsize=9)
ax.set_xlim(0, 90); ax.set_xlabel('top-1 accuracy, 18 shot types (5-fold CV by match, 67k dev strokes)'); ax.grid(axis='y', visible=False)
ax.set_title('Labelling shot type from video-measurable geometry', loc='left', fontsize=10, color=TXT)
plt.tight_layout(); plt.savefig(f'{OUT}/4_geom_shot_type.png', dpi=140); plt.close()

cm = pd.read_csv(f'{HERE}/results/geom_confusion.csv', index_col=0)
fig, ax = plt.subplots(figsize=(7.5, 6.5)); ax.grid(False)
ax.imshow(cm.values, cmap='Blues', vmin=0, vmax=1)
ax.set_xticks(range(18)); ax.set_xticklabels(cm.columns, rotation=60, ha='right', fontsize=8); ax.set_yticks(range(18)); ax.set_yticklabels(cm.index, fontsize=8)
for i in range(18): ax.text(i, i, f'{cm.values[i, i]:.2f}', ha='center', va='center', fontsize=7, color='white' if cm.values[i, i] > .5 else TXT)
ax.set_xlabel('predicted'); ax.set_ylabel('labelled'); ax.set_title('Geometry + hit height: recall per type (row-normalised)', loc='left', fontsize=10)
plt.tight_layout(); plt.savefig(f'{OUT}/5_geom_confusion.png', dpi=140); plt.close()

# 6 court diagrams of extracted strokes
fig, axs = plt.subplots(1, 2, figsize=(9, 8))
render.court_plot(f'{W}/china', 'China Open 2019 rally (extracted)', axs[0]); render.court_plot(f'{W}/japan24', 'Japan Open 2024 rally (extracted)', axs[1])
plt.tight_layout(); plt.savefig(f'{OUT}/6_court_strokes.png', dpi=130); plt.close()

# 7 annotated frames
cap = cv2.VideoCapture(f'{W}/china/annotated.mp4'); fr = []
for t in [st.frame_num.iloc[i] + 2 for i in [1, 5, 9, 13]]:
    cap.set(1, t); ok, f = cap.read(); fr.append(cv2.resize(f, (640, 360)))
cv2.imwrite(f'{OUT}/7_annotated_frames.jpg', np.vstack([np.hstack(fr[:2]), np.hstack(fr[2:])]), [cv2.IMWRITE_JPEG_QUALITY, 85])
print('ok')
