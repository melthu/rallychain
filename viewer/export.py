"""Perception's rally files -> the files viewer/index.html plays.

python viewer/export.py <in_dir> <titles.json> <site_dir>
in_dir holds <name>.json + <name>.mp4 per rally; titles.json maps group -> {name: title or
[title, note]}, in menu order.

Input JSON (metres: x across from the camera's left sideline, y from the far baseline to the near one, z up; every frame
index counts from the rally's first frame, which is clip frame 0): match, set, rally, fps, n_frames, camera{K,R,t},
flights[{hit_frame, side, hitter, type_pred, rms_px, P}], shuttleset[{hit_frame, shot, player, landing}],
frames[{shuttle_px [u, v, visible], players [near, far] or null, each {feet, kp: 17 COCO joints or null}}].
Pose is stood upright from 2D joints ('flat'); a 3D pose model fills the same `kp` and sets "pose_kind": "3d".

The page also needs three.min.js and OrbitControls.js from three@0.128.0 beside it. Clips are broadcast footage: they stay
out of this repository."""
import json, os, shutil, sys

SS_WINDOW = 8   # a ShuttleSet shot belongs to a detected hit within this many frames


def match_shots(flights, labels):
    """Same player first, then either (a hit given to the wrong player); closest pairs first. {flight index: label index}."""
    pairs = sorted((f['hitter'] != s['player'], abs(f['hit_frame'] - s['hit_frame']), i, j)
                   for i, f in enumerate(flights) for j, s in enumerate(labels))
    out = {}
    for _, d, i, j in pairs:
        if d <= SS_WINDOW and i not in out and j not in out.values():
            out[i] = j
    return out


def convert(J, title, clip):
    L = [s for s in J['shuttleset'] if s['shot'] != 'unknown' or s['landing']]   # unlabelled shots carry no usable time or landing
    m = match_shots(J['flights'], L)
    ss = lambda s: dict(frame=s['hit_frame'], type=s['shot'], hitter=s['player'], land=s['landing'])
    pose = {side: [fr['players'][k] and dict(feet=fr['players'][k]['feet'], j=fr['players'][k]['kp']) for fr in J['frames']]
            for k, side in enumerate(('near', 'far'))}
    return dict(match=J['match'], title=title, set=J['set'], rally=J['rally'], fps=J['fps'], n=J['n_frames'], clip=clip,
                cam={k: J['camera'][k] for k in 'KRt'}, pose_kind=J.get('pose_kind', 'flat'), pose=pose,
                track=[fr['shuttle_px'][:2] if fr['shuttle_px'][2] else None for fr in J['frames']],
                flights=[dict(f=f['hit_frame'], side=f['side'], hitter=f['hitter'], type=f['type_pred'], rms=f['rms_px'],
                              P=f['P'], ss=ss(L[m[i]]) if i in m else None) for i, f in enumerate(J['flights'])],
                unlabelled=len(J['shuttleset']) - len(L),
                missed=[ss(s) for j, s in enumerate(L) if j not in m.values()])


if __name__ == '__main__':
    src, titles, site = sys.argv[1:4]
    for d in ('data', 'clips'):
        os.makedirs(f'{site}/{d}', exist_ok=True)
    index = []
    for group, name, title in ((g, n, t) for g, d in json.load(open(titles)).items() for n, t in d.items()):
        title, note = title if isinstance(title, list) else (title, '')
        out = convert(json.load(open(f'{src}/{name}.json')), title, f'clips/{name}.mp4')
        json.dump(out, open(f'{site}/data/{name}.json', 'w'), separators=(',', ':'))
        shutil.copyfile(f'{src}/{name}.mp4', f'{site}/clips/{name}.mp4')
        index.append(dict(group=group, title=title, note=note, data=f'data/{name}.json'))
        print(title, '|', len(out['flights']), 'shots,', sum(f['ss'] is None for f in out['flights']), 'not in ShuttleSet,', len(out['missed']), 'missed')
    json.dump(index, open(f'{site}/rallies.json', 'w'), indent=1)
