"""One rally of perception/rally3d.build -> the JSON that viewer/index.html plays.

rally_json(match, r, cam, S, track, labels, title, clip) where
  r       one entry of build()['rallies']
  cam     dict(K, R, t) from perception/camera.calibrate (world: metres, x across from the camera's left sideline,
          y from the far baseline to the near one, z up; pixels of the 1280x720 clip)
  S       predicted strokes of the rally: clip frame index `i`, side, hitter, type
  track   (n, 3) tracked shuttle u, v, visible for the rally's frames
  labels  ShuttleSet strokes of the rally: frame (rally frame, float), hitter, type, x, y (landing, court metres), or None

All frames in the output count from the rally's first frame, which is also frame 0 of the clip.
Pose is a list of 17 COCO joints per player and frame in court metres, so a 3D pose model only has to replace
`pose` and set pose_kind='3d'.

The page also needs, beside index.html: rallies.json ([{title, data}]), the JSON and clip files it names, and
three.min.js + OrbitControls.js from three@0.128.0 (build/, examples/js/controls/). Clips are broadcast footage:
they stay out of this repository."""
import numpy as np

SS_WINDOW = 8   # a ShuttleSet stroke belongs to a predicted hit within this many frames, same player


def _r(a, k=3):
    return None if a is None or not np.all(np.isfinite(a)) else [round(float(v), k) for v in a]


def rally_json(match, r, cam, S, track, labels, title, clip, pose_kind='flat'):
    f0, n = r['start'], len(r['frames'])
    st = {int(s.i) - f0: s for s in S.itertuples()}
    flights, used = [], set()
    for fl in r['flights']:
        a = fl['i0'] - f0
        s = st.get(a) or st[min(st, key=lambda k: abs(k - a))]
        ss = None
        if labels is not None:
            c = [(abs(l.frame - a), j, l) for j, l in enumerate(labels.itertuples()) if j not in used and l.hitter == s.hitter]
            if c and min(c, key=lambda q: q[:2])[0] <= SS_WINDOW:
                _, j, l = min(c, key=lambda q: q[:2])
                used.add(j)
                ss = dict(frame=round(float(l.frame), 1), type=l.type, land=_r((l.x, l.y)), last=j == len(labels) - 1)
        flights.append(dict(f=a, side=fl['side'], hitter=s.hitter, type=s.type, rms=round(float(fl['rms_px']), 1),
                            P=[_r(p) for p in fl['P']], ss=ss))
    pose = {}
    for k, side in enumerate(('near', 'far')):
        pose[side] = [None if fr['players'][k] is None else dict(feet=_r(fr['players'][k]['feet']),
                      j=[_r(q, 2) if q is not None else None for q in fr['players'][k]['kp']]) for fr in r['frames']]
    names = {side: next((f['hitter'] for f in flights if f['side'] == side), side) for side in ('near', 'far')}
    return dict(match=match, title=title, set=r['set'], rally=r['rally'], fps=r['fps'], n=n, clip=clip,
                cam=dict(K=np.asarray(cam['K']).tolist(), R=np.asarray(cam['R']).tolist(), t=np.asarray(cam['t']).tolist()),
                names=names, hits=[h - f0 for h in r['hits']], flights=flights, pose_kind=pose_kind, pose=pose,
                track=[_r(t[:2], 1) if t[2] > 0 else None for t in track],
                ss_missing=[] if labels is None else [dict(frame=round(float(l.frame), 1), hitter=l.hitter, type=l.type)
                                                      for j, l in enumerate(labels.itertuples()) if j not in used])
